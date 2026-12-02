// Hitscan firearms (§6): raycast from the eyes, tracer particles, ammo from the
// inventory, fire rate from CONFIG cooldowns, scope zoom via camera FOV.
import { world, system, GameMode, EntityDamageCause } from "@minecraft/server";
import { CONFIG } from "../config.js";
import { add, scale, norm, dist, countItem, takeItem, heldItem, guard, alive } from "../core/util.js";
import { hudLine } from "../core/hud.js";

const lastShot = new Map(); // `${playerId}:${category}` -> tick

/** Families that player gunfire passes over without damage. */
const FRIENDLY = new Set(["ww2:ally_soldier", "ww2:map_marker", "minecraft:item", "minecraft:xp_orb"]);

/**
 * Generic hitscan shot usable by players, turrets and aircraft.
 * @param {import("@minecraft/server").Dimension} dim
 * @param {{x:number,y:number,z:number}} origin
 * @param {{x:number,y:number,z:number}} dir unit vector
 * @param {{damage:number, range:number, spread?:number}} w
 * @param {import("@minecraft/server").Entity | undefined} shooter
 * @param {(e: import("@minecraft/server").Entity) => boolean} [canHit]
 * @returns {{entity?: import("@minecraft/server").Entity, point: {x:number,y:number,z:number}}}
 */
export function hitscan(dim, origin, dir, w, shooter, canHit, tracer = "minecraft:basic_crit_particle") {
  const s = w.spread ?? 0;
  const d = norm({ x: dir.x + (Math.random() - 0.5) * s * 2, y: dir.y + (Math.random() - 0.5) * s * 2, z: dir.z + (Math.random() - 0.5) * s * 2 });
  let maxD = w.range;
  let point = add(origin, scale(d, w.range));
  try {
    const bh = dim.getBlockFromRay(origin, d, { maxDistance: w.range, includeLiquidBlocks: false, includePassableBlocks: false });
    if (bh) {
      const p = add(bh.block.location, bh.faceLocation);
      maxD = dist(origin, p);
      point = p;
    }
  } catch {}
  let hitEntity;
  try {
    const hits = dim.getEntitiesFromRay(origin, d, { maxDistance: maxD, ignoreBlockCollision: true });
    for (const h of hits) {
      const e = h.entity;
      if (!alive(e) || e === shooter) continue;
      if (shooter && (e.id === shooter.id)) continue;
      // don't hit the vehicle we sit in
      try {
        if (shooter && shooter.getComponent("minecraft:riding")?.entityRidingOn?.id === e.id) continue;
      } catch {}
      if (canHit && !canHit(e)) continue;
      hitEntity = e;
      point = add(origin, scale(d, h.distance));
      break;
    }
  } catch {}
  if (hitEntity) {
    try {
      hitEntity.applyDamage(w.damage, shooter ? { cause: EntityDamageCause.entityAttack, damagingEntity: shooter } : { cause: EntityDamageCause.entityExplosion });
    } catch {}
    try {
      dim.spawnParticle("minecraft:critical_hit_emitter", point);
    } catch {}
  } else {
    try {
      dim.spawnParticle("minecraft:basic_smoke_particle", point);
    } catch {}
  }
  // tracer
  const total = dist(origin, point);
  const step = Math.max(1.5, total / 24);
  for (let t = 1.2; t < total; t += step) {
    try {
      dim.spawnParticle(tracer, add(origin, scale(d, t)));
    } catch {}
  }
  return { entity: hitEntity, point };
}

/** Player gunfire: never damages allies or other players. */
export function playerCanHit(e) {
  if (FRIENDLY.has(e.typeId) || e.typeId === "minecraft:player") return false;
  try {
    if (e.getComponent("minecraft:type_family")?.hasTypeFamily("ww2_ally")) return false;
  } catch {}
  return true;
}

function fire(player, typeId) {
  const w = CONFIG.weapons[typeId];
  const key = `${player.id}:${w.category}`;
  const now = system.currentTick;
  if ((lastShot.get(key) ?? -9999) + w.cooldownTicks > now) return;
  // no shooting while flying/riding a turret: those have their own guns
  if (player.getComponent("minecraft:riding")) return;
  const creative = player.getGameMode() === GameMode.Creative;
  if (!creative) {
    if (countItem(player, w.ammo) <= 0) {
      player.playSound("random.click", { pitch: 1.6 });
      hudLine(player, "ammo", "§cOut of ammo! Craft rounds: copper ingot + gunpowder", 40);
      return;
    }
    takeItem(player, w.ammo, 1);
  }
  lastShot.set(key, now);
  try {
    player.startItemCooldown(w.category, w.cooldownTicks); // visual only; fire rate is enforced above
  } catch {}
  const dim = player.dimension;
  const origin = player.getHeadLocation();
  const dir = player.getViewDirection();
  const scoped = scopedPlayers.has(player.id);
  hitscan(dim, origin, dir, { ...w, spread: scoped ? w.spread * 0.25 : w.spread }, player, playerCanHit);
  dim.playSound(w.sound, origin, { volume: 1.2, pitch: 0.8 + Math.random() * 0.2 });
  try {
    dim.spawnParticle("minecraft:basic_smoke_particle", add(origin, scale(dir, 1.2)));
  } catch {}
  if (!creative) hudLine(player, "ammo", `§7Rounds: §f${countItem(player, w.ammo)}`, 40);
}

const scopedPlayers = new Set();

function scopeTick() {
  for (const p of world.getAllPlayers()) {
    const it = heldItem(p);
    const w = it ? CONFIG.weapons[it.typeId] : undefined;
    const want = !!(w?.scopeFov && p.isSneaking);
    const has = scopedPlayers.has(p.id);
    if (want && !has) {
      try {
        p.camera.setFov({ fov: w.scopeFov, easeOptions: { easeTime: 0.15 } });
        scopedPlayers.add(p.id);
        hudLine(p, "scope", "§7[scope]", 20);
      } catch {}
    } else if (!want && has) {
      scopedPlayers.delete(p.id);
      try {
        p.runCommand("camera @s fov_clear");
      } catch {
        try {
          p.camera.clear();
        } catch {}
      }
    }
  }
}

export function initGuns() {
  world.afterEvents.itemUse.subscribe(
    guard("gun fire", (ev) => {
      const id = ev.itemStack?.typeId;
      if (id && CONFIG.weapons[id]) fire(ev.source, id);
    })
  );
  system.runInterval(guard("scope", scopeTick), 4);
}
