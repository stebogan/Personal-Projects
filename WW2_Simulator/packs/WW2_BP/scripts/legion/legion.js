// Grey Legion units and obsidian spawn beacons (§3, §5).
import { world, system } from "@minecraft/server";
import { CONFIG } from "../config.js";
import { S, markDirty } from "../core/state.js";
import { logEvent, broadcast } from "../core/log.js";
import { guard, randRange, heldItem } from "../core/util.js";
import { hudLine } from "../core/hud.js";

export const LEGION = "ww2:legion";
export const ROLES = ["rifleman", "officer", "gunner", "miner"];

/**
 * Spawn one Grey Legion unit.
 * @param {import("@minecraft/server").Dimension} dim
 * @param {{x:number,y:number,z:number}} pos
 * @param {"rifleman"|"officer"|"gunner"|"miner"} role
 * @param {{garrison?:string, raid?:number}} tags
 */
export function spawnLegion(dim, pos, role = "rifleman", tags = {}) {
  try {
    const e = dim.spawnEntity(LEGION, pos, { spawnEvent: `ww2:as_${role}`, initialPersistence: true });
    e.setProperty("ww2:role", ROLES.indexOf(role));
    if (tags.garrison) e.setDynamicProperty("ww2:garrison", tags.garrison);
    if (tags.raid !== undefined) e.setDynamicProperty("ww2:raid", tags.raid);
    return e;
  } catch {
    return undefined;
  }
}

/** Find the base (outpost/capital) that owns a beacon at this location. */
function baseForBeacon(loc) {
  const bases = S.capital ? [...S.outposts, S.capital] : S.outposts;
  for (const b of bases) {
    for (const bp of b.beacons ?? []) if (bp.x === loc.x && bp.y === loc.y && bp.z === loc.z) return b;
  }
  return undefined;
}

/** Beacon removed (mined or nuked). */
export function onBeaconDestroyed(loc, how = "mined") {
  const base = baseForBeacon(loc);
  if (!base) return;
  base.beacons = base.beacons.filter((bp) => !(bp.x === loc.x && bp.y === loc.y && bp.z === loc.z));
  base.beaconsLeft = base.beacons.length;
  markDirty();
  if (base.beaconsLeft === 0) {
    logEvent(`All spawn beacons at ${base.name} destroyed (${how}). ${base.id === "capital" ? "" : "It can now be captured!"}`, true);
  } else {
    logEvent(`A spawn beacon at ${base.name} was destroyed (${base.beaconsLeft} left).`, true);
  }
}

const PICKS = new Set(["minecraft:diamond_pickaxe", "minecraft:netherite_pickaxe"]);
const lastAlarm = new Map();

function alarm(player, block) {
  const now = system.currentTick;
  if ((lastAlarm.get(player.id) ?? -999) > now - 100) return;
  lastAlarm.set(player.id, now);
  const dim = block.dimension;
  const loc = block.location;
  dim.playSound("mob.evocation_illager.prepare_summon", loc, { volume: 3 });
  hudLine(player, "alarm", "§cBEACON ALARM - the garrison is coming for you!", 60);
  // Nudge nearby Legion to retaliate against the miner (hurt_by_target).
  for (const e of dim.getEntities({ type: LEGION, location: loc, maxDistance: CONFIG.beacon.alarmRadius })) {
    try {
      e.applyDamage(1, { damagingEntity: player });
    } catch {}
  }
}

export function initLegion(registry) {
  // Beacon custom component: periodically tops up the local garrison.
  registry.registerCustomComponent("ww2:beacon", {
    onTick: guard("beacon tick", (ev) => {
      if (S.campaign.gameOver) return;
      const block = ev.block;
      const base = baseForBeacon(block.location);
      if (base && base.owner === "allied") return;
      const dim = block.dimension;
      const near = dim.getEntities({ type: LEGION, location: block.location, maxDistance: CONFIG.beacon.garrisonRadius });
      if (near.length >= CONFIG.beacon.garrisonCap) return;
      dim.spawnParticle("minecraft:large_explosion", block.center());
      for (let i = 0; i < CONFIG.beacon.garrisonSpawnCount; i++) {
        const role = Math.random() < CONFIG.raids.officerChance ? "officer" : "rifleman";
        spawnLegion(dim, { x: block.location.x + randRange(-3, 3), y: block.location.y + 1, z: block.location.z + randRange(-3, 3) }, role,
          { garrison: base?.id ?? "wild" });
      }
    }),
  });

  // Only diamond-tier pickaxes can mine a beacon.
  world.beforeEvents.playerBreakBlock.subscribe((ev) => {
    if (ev.block.typeId !== "ww2:spawn_beacon") return;
    const tool = ev.itemStack?.typeId;
    if (!tool || !PICKS.has(tool)) {
      ev.cancel = true;
      const p = ev.player;
      system.run(() => hudLine(p, "beacon", "§cOnly a diamond (or better) pickaxe can break a spawn beacon.", 60));
    }
  });

  world.afterEvents.entityHitBlock.subscribe(
    guard("beacon hit", (ev) => {
      if (ev.hitBlock?.typeId !== "ww2:spawn_beacon" || ev.damagingEntity.typeId !== "minecraft:player") return;
      const p = /** @type {import("@minecraft/server").Player} */ (ev.damagingEntity);
      const tool = heldItem(p)?.typeId;
      if (tool && PICKS.has(tool)) hudLine(p, "beacon", `§eMining the beacon... keep going (~${CONFIG.beacon.miningSeconds}s)`, 60);
      alarm(p, ev.hitBlock);
    })
  );

  world.afterEvents.playerBreakBlock.subscribe(
    guard("beacon broken", (ev) => {
      if (ev.brokenBlockPermutation.type.id !== "ww2:spawn_beacon") return;
      onBeaconDestroyed(ev.block.location, "mined");
      ev.dimension.playSound("random.explode", ev.block.location, { volume: 2 });
      broadcast(`§a${ev.player.name} destroyed a Grey Legion spawn beacon!`);
    })
  );
}

/** Count live legion within r of loc (loaded chunks only). */
export function legionNear(dim, loc, r) {
  return dim.getEntities({ type: LEGION, location: loc, maxDistance: r });
}

export function isLegion(e) {
  return e?.typeId === LEGION;
}

