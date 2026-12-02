// Grenades, satchel charges, aircraft bombs and structure damage (§6, §8.4).
import { world, system } from "@minecraft/server";
import { CONFIG } from "../config.js";
import { S } from "../core/state.js";
import { guard, dist } from "../core/util.js";
import { onRefineryDestroyed } from "../refinery/nukerace.js";
import { onRadarDestroyed } from "../warroom/radar.js";
import { detonateNuke } from "../endgame/nuke.js";

/**
 * Explosion that can also wreck hardened structures (refinery cores, radars)
 * when `structureRadius` > 0 (satchels and aircraft bombs only).
 */
export function blast(dim, loc, power, source, structureRadius = 0) {
  try {
    dim.createExplosion(loc, power, { breaksBlocks: CONFIG.explosionsBreakBlocks, causesFire: false, source });
  } catch {}
  if (structureRadius <= 0) return;
  // Allied compound radar
  const cr = S.compound.radar;
  if (cr?.alive && cr.pos && dist(cr.pos, loc) <= structureRadius) {
    breakBlockAt(dim, cr.pos, "ww2:radar");
    onRadarDestroyed("compound");
  }
  const bases = S.capital ? [...S.outposts, S.capital] : S.outposts;
  for (const b of bases) {
    if (!b.built) continue;
    if (b.refineryPos && b.refinery === "active" && dist(b.refineryPos, loc) <= structureRadius) {
      breakBlockAt(dim, b.refineryPos, "ww2:refinery_core");
      onRefineryDestroyed(b, source);
    }
    if (b.radar && b.radarAlive && dist(b.radar, loc) <= structureRadius) {
      breakBlockAt(dim, b.radar, "ww2:radar");
      onRadarDestroyed(b.id);
    }
  }
}

function breakBlockAt(dim, pos, typeId) {
  try {
    const b = dim.getBlock(pos);
    if (b && b.typeId === typeId) {
      b.setType("minecraft:air");
      dim.spawnParticle("minecraft:huge_explosion_emitter", pos);
    }
  } catch {}
}

const handled = new Set();
/** Bombs spawned by script are tracked here too, in case no hit event fires. */
const liveBombs = new Map(); // id -> {entity, source}

function onProjectileHit(projectile, location, source) {
  if (!projectile) return;
  if (handled.has(projectile.id)) return;
  handled.add(projectile.id);
  if (handled.size > 500) handled.clear();
  liveBombs.delete(projectile.id);
  const type = projectile.typeId;
  const dim = projectile.dimension;
  if (type === "ww2:grenade_projectile") {
    const fuse = Math.max(1, CONFIG.grenade.fuseTicks - 20);
    system.runTimeout(() => {
      let loc = location;
      try {
        if (projectile.isValid) {
          loc = projectile.location;
          projectile.remove();
        }
      } catch {}
      blast(dim, loc, CONFIG.grenade.power, source);
    }, fuse);
  } else if (type === "ww2:bomb") {
    let isNuke = false;
    try {
      isNuke = projectile.getDynamicProperty("ww2:nuke") === true;
      projectile.remove();
    } catch {}
    if (isNuke) detonateNuke(dim, location, source);
    else blast(dim, location, CONFIG.aircraft.bombPower, source, 6);
  }
}

function pollBombs() {
  for (const [id, rec] of liveBombs) {
    const b = rec.entity;
    let gone = false;
    try {
      gone = !b.isValid;
    } catch {
      gone = true;
    }
    if (gone) {
      liveBombs.delete(id);
      continue;
    }
    let landed = b.isOnGround || system.currentTick - rec.born > 400;
    if (!landed) {
      try {
        const below = b.dimension.getBlock({ x: b.location.x, y: b.location.y - 0.6, z: b.location.z });
        landed = !!below && !below.isAir && !below.isLiquid;
        if (below?.isLiquid) landed = true;
      } catch {}
    }
    if (landed) onProjectileHit(b, b.location, rec.source);
  }
}

export function initExplosives(registry) {
  system.runInterval(guard("bombs", pollBombs), 2);
  world.afterEvents.projectileHitBlock.subscribe(
    guard("proj hit block", (ev) => onProjectileHit(ev.projectile, ev.location, ev.source))
  );
  world.afterEvents.projectileHitEntity.subscribe(
    guard("proj hit entity", (ev) => onProjectileHit(ev.projectile, ev.location, ev.source))
  );

  // Armed satchel charge block: beeps, then detonates.
  registry.registerCustomComponent("ww2:satchel", {
    onPlace: guard("satchel place", (ev) => {
      const dim = ev.block.dimension;
      const loc = { ...ev.block.location };
      dim.playSound("random.fuse", loc);
      const fuse = CONFIG.satchel.fuseTicks;
      for (let t = 20; t < fuse; t += 20) system.runTimeout(() => dim.playSound("random.click", loc, { pitch: 2 }), t);
      system.runTimeout(() => {
        try {
          const b = dim.getBlock(loc);
          if (!b || b.typeId !== "ww2:satchel_block") return; // defused (picked up)
          b.setType("minecraft:air");
        } catch {
          return;
        }
        blast(dim, { x: loc.x + 0.5, y: loc.y + 0.5, z: loc.z + 0.5 }, CONFIG.satchel.power, undefined, CONFIG.satchel.structureRadius);
      }, fuse);
    }),
  });
}

/** Drop a bomb (aircraft). */
export function dropBomb(dim, loc, velocity, nuke = false, source = undefined) {
  try {
    const b = dim.spawnEntity("ww2:bomb", loc);
    if (nuke) b.setDynamicProperty("ww2:nuke", true);
    b.applyImpulse(velocity);
    liveBombs.set(b.id, { entity: b, source, born: system.currentTick });
    return b;
  } catch {
    return undefined;
  }
}
