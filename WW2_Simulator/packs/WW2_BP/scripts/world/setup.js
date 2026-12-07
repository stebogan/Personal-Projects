// First-load campaign generation, compound placement, lazy outpost/capital
// construction, discovery, and vanilla pillager suppression.
import { world, system } from "@minecraft/server";
import { CONFIG } from "../config.js";
import { S, markDirty, saveState } from "../core/state.js";
import { logEvent, titleAll, debugLog } from "../core/log.js";
import { makeRng, overworld, dist2D, players, guard, every } from "../core/util.js";
import { build, withLoaded, medianGround } from "./builder.js";
import { compoundPlan, outpostPlan, capitalPlan } from "./blueprints.js";

const NAMES = ["Anvil", "Bastion", "Cinder", "Dagger", "Ember", "Flint", "Granite", "Hammer", "Iron Gate", "Jackal",
  "Kestrel", "Lancet"];

function hashSeed(str) {
  let h = 2166136261;
  for (const c of String(str)) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return h >>> 0;
}

/** Decide where everything goes. Deterministic per world seed. */
export function generateLayout() {
  const seed = hashSeed(world.seed ?? Date.now());
  const rng = makeRng(seed);
  const W = CONFIG.world;
  S.campaign.seed = seed;
  S.outposts = [];
  const n = W.outpostCount;
  const offset = rng() * Math.PI * 2;
  for (let i = 0; i < n; i++) {
    const ang = offset + (i / n) * Math.PI * 2 + (rng() - 0.5) * (Math.PI / n);
    const d = W.outpostMinDist + rng() * (W.outpostMaxDist - W.outpostMinDist);
    S.outposts.push({
      id: `op${i + 1}`,
      name: `Outpost ${NAMES[i % NAMES.length]}`,
      x: Math.round(Math.cos(ang) * d),
      z: Math.round(Math.sin(ang) * d),
      y: null,
      built: false,
      owner: "legion", // legion | allied
      refinery: "active", // active | destroyed | captured
      beacons: [], // positions, filled when built
      beaconsLeft: 1,
      radar: null,
      radarAlive: true,
      flag: null,
      discovered: false,
      capture: 0,
      lastSeenDay: -1,
    });
  }
  const cang = rng() * Math.PI * 2;
  const cd = W.capitalMinDist + rng() * (W.capitalMaxDist - W.capitalMinDist);
  S.capital = {
    id: "capital",
    name: "Legion Capital",
    x: Math.round(Math.cos(cang) * cd),
    z: Math.round(Math.sin(cang) * cd),
    y: null,
    built: false,
    owner: "legion",
    refinery: "active",
    beacons: [],
    beaconsLeft: 4,
    radar: null,
    radarAlive: true,
    discovered: false,
    core: null,
    destroyed: false,
  };
  S.campaign.initialized = true;
  S.campaign.startTime = world.getAbsoluteTime();
  markDirty();
  debugLog(`layout generated, capital at ${S.capital.x},${S.capital.z}`);
}

let compoundBuilding = false;

const samePos = (a, b) => !!a && !!b && a.x === b.x && a.y === b.y && a.z === b.z;

/**
 * Repair mode: re-run only terrain and buildings. Drops entity spawns and
 * chest refills, and doesn't resurrect things the players already destroyed.
 * @param {import("./builder.js").Plan} plan
 * @param {(op: any) => boolean} keepSet  return false to skip a block placement
 */
function stripForRepair(plan, keepSet) {
  plan.ops = plan.ops.filter((op) => op.t === "fill" || (op.t === "set" && keepSet(op)));
}

export async function buildCompound() {
  if (compoundBuilding) return;
  compoundBuilding = true;
  titleAll("§6Allied Command", "§7Constructing the compound...");
  // A rebuild reuses the original floor level so it lines up with what exists.
  let gy = S.compound.info ? S.campaign.groundY : undefined;
  if (gy === undefined) {
    const ground = await withLoaded(0, 64, 0, (dim) => medianGround(dim, 0, 0, 60));
    gy = Math.min(ground.y + 1, 120);
  }
  S.campaign.groundY = gy;
  const repair = S.campaign.compoundBuilt;
  const { plan, info } = compoundPlan(0, gy, 0);
  if (repair) stripForRepair(plan, (op) => !(op.block === "ww2:radar" && !S.compound.radar?.alive));
  await build("compound", plan);
  S.compound.info = info;
  if (!repair) {
    S.compound.radar = { alive: true, pos: info.radar };
    S.compound.turretsAlive = info.sentries.length + info.aa.length;
  }
  S.campaign.compoundBuilt = true;
  world.setDefaultSpawnLocation(info.spawn);
  markDirty();
  saveState(true);
  for (const p of players()) {
    try {
      p.teleport({ x: info.spawn.x + 0.5, y: info.spawn.y, z: info.spawn.z + 0.5 }, { dimension: overworld() });
      p.setSpawnPoint({ ...info.spawn, dimension: overworld() });
    } catch {}
  }
  titleAll("§aCompound ready", `§7Hold the line against ${CONFIG.faction.enemyName}`);
  logEvent("Compound construction complete. Radar online.", true);
  compoundBuilding = false;
}

const building = new Set();

async function buildBase(rec, isCapital) {
  if (building.has(rec.id)) return;
  building.add(rec.id);
  try {
    const half = isCapital ? CONFIG.world.capitalSize / 2 : CONFIG.world.outpostSize / 2;
    let gy = rec.y;
    if (gy === null || gy === undefined) {
      const ground = await withLoaded(rec.x, 64, rec.z, (dim) => medianGround(dim, rec.x, rec.z, half - 4));
      gy = Math.min(ground.y + 1, 140);
    }
    rec.y = gy;
    const { plan, info } = isCapital ? capitalPlan(rec.x, gy, rec.z, rec) : outpostPlan(rec.x, gy, rec.z, rec);
    if (rec.everCompleted) {
      // Repair: keep the campaign state, don't re-place what was destroyed.
      stripForRepair(plan, (op) => {
        if (op.block === "ww2:spawn_beacon") return rec.beacons.some((b) => samePos(b, op.p));
        if (op.block === "ww2:refinery_core") return rec.refinery !== "destroyed";
        if (op.block === "ww2:radar") return !!rec.radarAlive;
        if (op.block === "ww2:capture_flag") return rec.owner !== "allied";
        return true;
      });
    } else {
      rec.beacons = info.beacons;
      rec.origBeacons = info.beacons.map((p) => ({ ...p }));
      rec.beaconsLeft = info.beacons.length;
    }
    rec.radar = info.radar;
    rec.refineryPos = info.refinery;
    rec.flag = info.flag ?? null;
    rec.pad = info.pad ?? null;
    if (isCapital) rec.core = info.core;
    rec.built = true; // mark before building so it is never built twice
    markDirty();
    await build(rec.id, plan);
    rec.buildComplete = true;
    rec.everCompleted = true;
    markDirty();
    logEvent(`Scouts report ${rec.name} sighted.`, false);
    saveState(true);
  } finally {
    building.delete(rec.id);
  }
}

/** All bases (outposts + capital) as one list. */
export function allBases() {
  return S.capital ? [...S.outposts, S.capital] : [...S.outposts];
}
export function baseById(id) {
  if (id === "capital") return S.capital;
  return S.outposts.find((o) => o.id === id);
}

function lazyBuildTick() {
  if (!S.campaign.initialized) return;
  for (const rec of allBases()) {
    // (re)build when never built, or when a server restart interrupted the build
    if ((rec.built && rec.buildComplete) || building.has(rec.id)) continue;
    const isCapital = rec.id === "capital";
    const reach = CONFIG.world.lazyBuildDistance + (isCapital ? CONFIG.world.capitalSize : CONFIG.world.outpostSize) / 2;
    for (const p of players()) {
      if (p.dimension.id !== "minecraft:overworld") continue;
      if (dist2D(p.location, rec) < reach) {
        buildBase(rec, isCapital);
        break;
      }
    }
  }
  // Discovery by being close
  for (const rec of allBases()) {
    if (rec.discovered) continue;
    for (const p of players()) {
      if (dist2D(p.location, rec) < 160) {
        rec.discovered = true;
        markDirty();
        logEvent(`${rec.name} discovered at ${rec.x}, ${rec.z}.`, true);
        break;
      }
    }
  }
}

export function initWorldSetup() {
  // Vanilla pillagers never appear; the Grey Legion only comes from beacons.
  world.afterEvents.entitySpawn.subscribe(
    guard("pillager suppression", (ev) => {
      if (!CONFIG.world.suppressVanillaPillagers) return;
      const e = ev.entity;
      if (e.typeId === "minecraft:pillager" || e.typeId === "minecraft:ravager") {
        system.run(() => {
          try {
            if (e.isValid) e.remove();
          } catch {}
        });
      }
    })
  );

  world.afterEvents.playerSpawn.subscribe(
    guard("player spawn", (ev) => {
      if (!ev.initialSpawn) return;
      const p = ev.player;
      if (S.compound.info?.spawn && !p.getDynamicProperty("ww2:joined")) {
        p.setDynamicProperty("ww2:joined", true);
        system.runTimeout(() => {
          try {
            const sp = S.compound.info.spawn;
            p.teleport({ x: sp.x + 0.5, y: sp.y, z: sp.z + 0.5 }, { dimension: overworld() });
            p.setSpawnPoint({ ...sp, dimension: overworld() });
            p.sendMessage(`§6[Allied Command]§r Welcome, soldier. Gather resources, gear up at the Armory, and stop ${CONFIG.faction.enemyName} from finishing their bomb.`);
          } catch {}
        }, 20);
      }
    })
  );

  every(40, "lazy build", lazyBuildTick);
}

/** Called once the world is loaded and state is in memory. */
export function startCampaignIfNeeded() {
  if (!S.campaign.initialized) generateLayout();
  if (!S.campaign.compoundBuilt) {
    // Wait for a player so the origin area is near something loaded on Realms.
    const h = system.runInterval(() => {
      if (players().length === 0) return;
      system.clearRun(h);
      buildCompound();
    }, 40);
  }
}
