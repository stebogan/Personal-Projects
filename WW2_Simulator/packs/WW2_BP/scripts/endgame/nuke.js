// Staged nuclear detonation (§13.1). Never one giant vanilla explosion:
// flash -> expanding shockwave that clears blocks shell by shell -> fire ring
// -> lingering fallout zone.
import { world, system, BlockVolume, EntityDamageCause } from "@minecraft/server";
import { CONFIG, DAY_TICKS } from "../config.js";
import { S, markDirty } from "../core/state.js";
import { logEvent, soundAll } from "../core/log.js";
import { dist, dist2D, players, randRange } from "../core/util.js";
import { onBeaconDestroyed } from "../legion/legion.js";
import { onRefineryDestroyed } from "../refinery/nukerace.js";
import { onRadarDestroyed } from "../warroom/radar.js";
import { victory, defeat } from "./endgame.js";

const AIR = "minecraft:air";

/**
 * @param {import("@minecraft/server").Dimension} dim
 * @param {{x:number,y:number,z:number}} at
 * @param {import("@minecraft/server").Entity | undefined} source
 */
/**
 * Is a point inside the blast volume? Cylinder of radius R from the crater
 * floor up to blastHeight above the impact point.
 */
function inBlast(p, c) {
  const R = CONFIG.nuke.blastRadius;
  return dist2D(p, c) <= R && p.y >= c.y - CONFIG.nuke.craterDepth - 2 && p.y <= c.y + CONFIG.nuke.blastHeight;
}

/**
 * @param {import("@minecraft/server").Dimension} dim
 * @param {{x:number,y:number,z:number}} at
 * @param {import("@minecraft/server").Entity | undefined} source
 */
export function detonateNuke(dim, at, source) {
  const R = CONFIG.nuke.blastRadius;
  const c = { x: Math.floor(at.x), y: Math.floor(at.y), z: Math.floor(at.z) };
  let enemyBomb = false;
  try {
    enemyBomb = !!source && (source.typeId === "ww2:nuke_bomber" || source.getDynamicProperty("ww2:faction") === "legion");
  } catch {}

  // --- flash ---------------------------------------------------------------
  soundAll("random.explode", 0.3);
  for (const p of players()) {
    const d = dist(p.location, c);
    if (d > 600) continue;
    try {
      p.camera.fade({ fadeColor: { red: 1, green: 1, blue: 0.95 }, fadeTime: { fadeInTime: 0.05, holdTime: 0.6, fadeOutTime: 2.5 } });
      p.playSound("ambient.weather.thunder", { volume: 1, pitch: 0.5 });
    } catch {}
  }
  logEvent(`NUCLEAR DETONATION at ${c.x}, ${c.z}!`, true);

  // --- strategic consequences (applied immediately) --------------------------
  const bases = S.capital ? [...S.outposts, S.capital] : S.outposts;
  for (const b of bases) {
    for (const bp of [...(b.beacons ?? [])]) if (inBlast(bp, c)) onBeaconDestroyed(bp, "nuked");
    if (b.refineryPos && inBlast(b.refineryPos, c) && (b.refinery === "active" || b.refinery === "captured")) onRefineryDestroyed(b, source);
    if (b.radar && b.radarAlive && inBlast(b.radar, c)) onRadarDestroyed(b.id, true);
  }
  if (S.compound.radar?.alive && S.compound.radar.pos && inBlast(S.compound.radar.pos, c)) onRadarDestroyed("compound", true);
  S.fallout.push({ x: c.x, y: c.y, z: c.z, r: R * CONFIG.nuke.falloutRadiusMultiplier, until: world.getAbsoluteTime() + CONFIG.nuke.falloutDays * DAY_TICKS });
  markDirty();

  // win / lose checks
  const cap = S.capital;
  const coreHit = cap && dist2D(cap.core ?? cap, c) <= R + 4;
  const compoundHit = dist2D({ x: 0, z: 0 }, c) <= R + CONFIG.world.compoundSize / 2;
  if (coreHit && !enemyBomb) {
    cap.destroyed = true;
    system.runTimeout(() => victory("The Legion capital has been destroyed by an atomic bomb."), 140);
  } else if (compoundHit && enemyBomb) {
    system.runTimeout(() => defeat("A Legion atomic bomb destroyed the compound."), 140);
  }

  // --- shockwave ------------------------------------------------------------------
  startShockwave(dim, c, R).catch((e) => console.warn(`[ww2] nuke shockwave: ${e}`));
}

let blastCounter = 0;

/**
 * Load the whole blast area first. Without this, chunks the player wasn't
 * near (or that weren't simulated) were silently skipped, leaving a crater
 * cleared on one side only.
 */
async function startShockwave(dim, c, R) {
  const mgr = world.tickingAreaManager;
  const pad = R + 8;
  const id = `ww2:nuke_${blastCounter++}`;
  const opts = { dimension: dim, from: { x: c.x - pad, y: c.y, z: c.z - pad }, to: { x: c.x + pad, y: c.y, z: c.z + pad } };
  let held = false;
  try {
    for (let i = 0; i < 40 && !mgr.hasCapacity(opts); i++) await system.waitTicks(5);
    if (mgr.hasCapacity(opts)) {
      // don't wait forever: if loading stalls, blast what we can and retry the rest
      await Promise.race([mgr.createTickingArea(id, opts), system.waitTicks(100)]);
      held = true;
    }
  } catch (e) {
    console.warn(`[ww2] nuke: could not load the blast area (${e}); blasting loaded chunks only`);
  }
  const release = () => {
    if (!held) return;
    try {
      mgr.removeTickingArea(id);
    } catch {}
  };
  system.runJob(shockwave(dim, c, R, release));
}

/** Clear vertical block columns, expanding outward from the centre. */
function* shockwave(dim, c, R, release) {
  const N = CONFIG.nuke;
  const columns = [];
  for (let dx = -R; dx <= R; dx++)
    for (let dz = -R; dz <= R; dz++) {
      const h = Math.hypot(dx, dz);
      if (h > R) continue;
      const k = Math.sqrt(Math.max(0, 1 - (h / R) ** 2));
      columns.push({
        dx, dz, h,
        bottom: c.y - Math.round(N.craterDepth * k), // bowl-shaped crater
        top: c.y + Math.round(N.blastHeight * (0.7 + 0.3 * k)), // tall, slightly domed column
      });
    }
  columns.sort((a, b) => a.h - b.h);
  const filter = { blockFilter: { excludeTypes: ["minecraft:bedrock", "minecraft:barrier", "minecraft:command_block"] } };
  const failed = [];
  const clear = (col) => {
    const y0 = Math.max(-63, col.bottom), y1 = Math.min(319, col.top);
    try {
      for (let y = y0; y <= y1; y += 128) // one call per column in practice
        dim.fillBlocks(new BlockVolume({ x: c.x + col.dx, y, z: c.z + col.dz }, { x: c.x + col.dx, y: Math.min(y1, y + 127), z: c.z + col.dz }), AIR, filter);
      return true;
    } catch {
      return false;
    }
  };
  let n = 0;
  let front = 0;
  const hurt = new Set();
  for (const col of columns) {
    if (!clear(col)) failed.push(col);
    if (col.h > front + 3) {
      front = col.h;
      shockFront(dim, c, front, hurt);
    }
    if (++n % N.columnsPerTick === 0) yield;
  }
  shockFront(dim, c, R + 1, hurt);
  // Retry columns whose chunks weren't ready yet.
  for (let attempt = 0; attempt < 3 && failed.length; attempt++) {
    for (let t = 0; t < 20; t++) yield;
    const again = failed.splice(0);
    for (const col of again) {
      if (!clear(col)) failed.push(col);
      if (++n % N.columnsPerTick === 0) yield;
    }
  }
  if (failed.length) console.warn(`[ww2] nuke: ${failed.length} columns were in unloaded chunks and stayed intact`);
  // fire ring + mushroom cloud
  for (let k = 0; k < 80; k++) {
    const a = Math.random() * Math.PI * 2;
    const r = R + randRange(-2, 8);
    const x = Math.floor(c.x + Math.cos(a) * r), z = Math.floor(c.z + Math.sin(a) * r);
    try {
      const top = dim.getTopmostBlock({ x, z });
      if (top) {
        const above = top.above();
        if (above?.isAir) above.setType("minecraft:fire");
      }
    } catch {}
    if (k % 10 === 0) yield;
  }
  release();
  for (let t = 0; t < 200; t++) {
    if (t % 4 === 0) {
      for (let h = 0; h < 48; h += 4) {
        try {
          dim.spawnParticle(h > 34 ? "minecraft:huge_explosion_emitter" : "minecraft:large_explosion", { x: c.x + randRange(-3, 3), y: c.y + h + t * 0.15, z: c.z + randRange(-3, 3) });
        } catch {}
      }
    }
    yield;
  }
}

/** Particles + damage for everything the shockwave front has reached. */
function shockFront(dim, c, front, hurt) {
  const R = CONFIG.nuke.blastRadius;
  for (let k = 0; k < 10; k++) {
    const a = Math.random() * Math.PI * 2;
    try {
      dim.spawnParticle("minecraft:huge_explosion_emitter", { x: c.x + Math.cos(a) * front, y: c.y + randRange(0, CONFIG.nuke.blastHeight / 2), z: c.z + Math.sin(a) * front });
    } catch {}
  }
  try {
    // query a sphere big enough to contain the cylinder slice, then test exactly
    const reach = Math.hypot(Math.min(front * 1.6, R * 1.6) + 4, CONFIG.nuke.blastHeight + 10);
    for (const e of dim.getEntities({ location: c, maxDistance: reach })) {
      if (hurt.has(e.id) || e.typeId === "ww2:map_marker") continue;
      const h = dist2D(e.location, c);
      const dy = e.location.y - c.y;
      if (h > front * 1.6 || dy < -CONFIG.nuke.craterDepth - 4 || dy > CONFIG.nuke.blastHeight + 10) continue;
      hurt.add(e.id);
      const dmg = h <= R ? 500 : Math.max(0, 60 * (1 - (h - R) / (R * 0.6)));
      if (dmg > 0) e.applyDamage(dmg, { cause: EntityDamageCause.entityExplosion });
    }
  } catch {}
}

// ---------------------------------------------------------------------------
// Placeable atomic bomb: right-click the bomb item on a block to place it,
// power it with redstone to detonate.
// ---------------------------------------------------------------------------
function detonateBlock(block, how) {
  const dim = block.dimension;
  const loc = { ...block.location };
  try {
    if (block.typeId !== "ww2:nuke_block") return;
    block.setType("minecraft:air");
  } catch {
    return;
  }
  logEvent(`A placed atomic bomb was ${how}!`, true);
  dim.playSound("beacon.activate", loc, { volume: 4, pitch: 0.5 });
  detonateNuke(dim, { x: loc.x + 0.5, y: loc.y, z: loc.z + 0.5 }, undefined);
}

export function initNukeBlock(registry) {
  registry.registerCustomComponent("ww2:nuke_block", {
    onPlace: (ev) => {
      for (const p of ev.dimension.getPlayers({ location: ev.block.location, maxDistance: 12 }))
        p.sendMessage("§e☢ Atomic bomb placed. Power it with redstone (lever, button, plate...) to detonate. Mine it to pick it back up.");
    },
    // Fires when a redstone signal >= min_power reaches the block.
    onRedstoneUpdate: (ev) => {
      if (ev.powerLevel > 0) detonateBlock(ev.block, "triggered by redstone");
    },
    // Backup in case the engine skips the redstone event (e.g. powered on load).
    onTick: (ev) => {
      try {
        if ((ev.block.getRedstonePower() ?? 0) > 0) detonateBlock(ev.block, "triggered by redstone");
      } catch {}
    },
    onPlayerInteract: (ev) => {
      ev.player?.sendMessage("§e☢ Power this block with redstone to detonate it.");
    },
  });
}

/** Radiation from fallout zones is handled by radiation.js; this cleans up. */
export function pruneFallout() {
  const now = world.getAbsoluteTime();
  const before = S.fallout.length;
  S.fallout = S.fallout.filter((f) => f.until > now);
  if (S.fallout.length !== before) markDirty();
}

