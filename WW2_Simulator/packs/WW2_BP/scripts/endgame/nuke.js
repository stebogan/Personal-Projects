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
export function detonateNuke(dim, at, source) {
  const R = CONFIG.nuke.blastRadius;
  const c = { x: Math.floor(at.x), y: Math.floor(at.y), z: Math.floor(at.z) };
  const enemyBomb = !!source && (source.typeId === "ww2:nuke_bomber" || source.getDynamicProperty?.("ww2:faction") === "legion");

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
    for (const bp of [...(b.beacons ?? [])]) if (dist(bp, c) <= R) onBeaconDestroyed(bp, "nuked");
    if (b.refineryPos && dist(b.refineryPos, c) <= R && (b.refinery === "active" || b.refinery === "captured")) onRefineryDestroyed(b, source);
    if (b.radar && b.radarAlive && dist(b.radar, c) <= R) onRadarDestroyed(b.id, true);
  }
  if (S.compound.radar?.alive && S.compound.radar.pos && dist(S.compound.radar.pos, c) <= R) onRadarDestroyed("compound", true);
  S.fallout.push({ x: c.x, y: c.y, z: c.z, r: R * CONFIG.nuke.falloutRadiusMultiplier, until: world.getAbsoluteTime() + CONFIG.nuke.falloutDays * DAY_TICKS });
  markDirty();

  // win / lose checks
  const cap = S.capital;
  const coreHit = cap && dist2D(cap.core ?? cap, c) <= R + 4;
  const compoundHit = dist2D({ x: 0, z: 0 }, c) <= R + CONFIG.world.compoundSize / 2;
  if (coreHit && !enemyBomb) {
    cap.destroyed = true;
    system.runTimeout(() => victory("The Legion capital has been destroyed by your atomic bomb."), 140);
  } else if (compoundHit && enemyBomb) {
    system.runTimeout(() => defeat("A Legion atomic bomb destroyed the compound."), 140);
  }

  // --- shockwave job -------------------------------------------------------------
  system.runJob(shockwave(dim, c, R));
}

function* shockwave(dim, c, R) {
  // Build line segments (along Z) of an ellipsoid: full radius above, half below.
  const lines = [];
  const down = Math.round(R * 0.5);
  for (let dy = -down; dy <= R; dy++) {
    const ry = dy < 0 ? dy / down : dy / R;
    for (let dx = -R; dx <= R; dx++) {
      const rx = dx / R;
      const s = 1 - rx * rx - ry * ry;
      if (s <= 0) continue;
      const h = Math.floor(Math.sqrt(s) * R);
      lines.push({ dx, dy, h, d: Math.hypot(dx, dy * (dy < 0 ? 2 : 1)) });
    }
  }
  lines.sort((a, b) => a.d - b.d);
  const perTick = CONFIG.nuke.linesPerTick;
  const filter = { blockFilter: { excludeTypes: ["minecraft:bedrock", "minecraft:barrier", "minecraft:command_block"] } };
  let n = 0;
  let front = 0;
  const hurt = new Set();
  for (const L of lines) {
    const y = c.y + L.dy;
    if (y < -63 || y > 319) continue;
    try {
      dim.fillBlocks(new BlockVolume({ x: c.x + L.dx, y, z: c.z - L.h }, { x: c.x + L.dx, y, z: c.z + L.h }), AIR, filter);
    } catch {}
    if (L.d > front + 3) {
      front = L.d;
      // shockwave front: particles + entity damage for this shell
      for (let k = 0; k < 10; k++) {
        const a = Math.random() * Math.PI * 2;
        try {
          dim.spawnParticle("minecraft:huge_explosion_emitter", { x: c.x + Math.cos(a) * front, y: c.y + randRange(0, front / 2), z: c.z + Math.sin(a) * front });
        } catch {}
      }
      try {
        for (const e of dim.getEntities({ location: c, maxDistance: front * 1.5 + 4 })) {
          if (hurt.has(e.id) || e.typeId === "ww2:map_marker") continue;
          hurt.add(e.id);
          const d = dist(e.location, c);
          const dmg = d <= R ? 500 : Math.max(0, 60 * (1 - (d - R) / (R * 0.6)));
          if (dmg > 0) e.applyDamage(dmg, { cause: EntityDamageCause.entityExplosion });
        }
      } catch {}
    }
    if (++n % perTick === 0) yield;
  }
  // fire ring + mushroom cloud
  for (let k = 0; k < 80; k++) {
    const a = Math.random() * Math.PI * 2;
    const r = R + randRange(-4, 8);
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
  for (let t = 0; t < 200; t++) {
    if (t % 4 === 0) {
      for (let h = 0; h < 40; h += 4) {
        try {
          dim.spawnParticle(h > 28 ? "minecraft:huge_explosion_emitter" : "minecraft:large_explosion", { x: c.x + randRange(-3, 3), y: c.y + h + t * 0.1, z: c.z + randRange(-3, 3) });
        } catch {}
      }
    }
    yield;
  }
}

/** Radiation from fallout zones is handled by radiation.js; this cleans up. */
export function pruneFallout() {
  const now = world.getAbsoluteTime();
  const before = S.fallout.length;
  S.fallout = S.fallout.filter((f) => f.until > now);
  if (S.fallout.length !== before) markDirty();
}

