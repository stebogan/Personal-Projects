// Sentry machine guns and AA guns (§7.3).
// Rideable turret entities. A player rider aims with their view and fires a
// burst with attack (left-click / tap). JUMP is not used because Bedrock
// dismounts riders who press it. A soldier/Legion gunner rider makes the
// turret aim and fire on its own. Ammo is stored on the turret.
import { world, system } from "@minecraft/server";
import { CONFIG } from "../config.js";
import { S, markDirty } from "../core/state.js";
import { logEvent } from "../core/log.js";
import { guard, add, sub, norm, dist, takeItem, players } from "../core/util.js";
import { hudLine } from "../core/hud.js";
import { hitscan } from "../combat/guns.js";

export const TURRETS = ["ww2:sentry", "ww2:aa_gun"];
const cfgFor = (e) => (e.typeId === "ww2:aa_gun" ? CONFIG.turrets.aa : CONFIG.turrets.sentry);

export function spawnTurret(dim, type, pos, faction, baseId) {
  try {
    // idempotent: an interrupted build that re-runs must not stack turrets
    if (baseId !== "field" && dim.getEntities({ families: ["ww2_turret"], location: pos, maxDistance: 1.5 }).length) return undefined;
    const t = dim.spawnEntity(type, pos, { spawnEvent: faction === "legion" ? "ww2:set_legion" : "ww2:set_allied", initialPersistence: true });
    t.setProperty("ww2:faction", faction === "legion" ? 1 : 0);
    t.setDynamicProperty("ww2:faction", faction);
    t.setDynamicProperty("ww2:base", baseId);
    t.setDynamicProperty("ww2:ammo", cfgFor(t).startAmmo);
    return t;
  } catch (e) {
    console.warn(`[ww2] spawnTurret failed: ${e}`);
    return undefined;
  }
}

export function turretFaction(t) {
  return t.getDynamicProperty("ww2:faction") === "legion" ? "legion" : "allied";
}

const lastFire = new Map();
/** Swings that count as "pull the trigger" (not placing/using/interacting). */
const NOT_TRIGGER = new Set(["Build", "Interact", "DropItem", "Event", "UseItem", "ThrownItem"]);
const bursts = new Map(); // playerId -> shots left in the current burst

function riderOf(t) {
  try {
    return t.getComponent("minecraft:rideable")?.getRiders()[0];
  } catch {
    return undefined;
  }
}

function hasFamily(e, fam) {
  try {
    return !!e.getComponent("minecraft:type_family")?.hasTypeFamily(fam);
  } catch {
    return false;
  }
}

/** Whether a target is a valid enemy for this turret. */
function isEnemyOf(turret, e) {
  const aa = turret.typeId === "ww2:aa_gun";
  const fac = turretFaction(turret);
  if (aa) {
    if (!hasFamily(e, "ww2_plane")) return false;
    if (e.typeId === "ww2:nuke_bomber") return fac === "allied";
    const pf = e.getDynamicProperty("ww2:faction") === "legion" ? "legion" : "allied";
    return pf !== fac;
  }
  if (hasFamily(e, "ww2_plane") || hasFamily(e, "ww2_marker")) return false;
  if (fac === "allied") return e.typeId === "ww2:legion";
  return e.typeId === "minecraft:player" || e.typeId === "ww2:ally_soldier";
}

function canHitFor(turret) {
  return (e) => isEnemyOf(turret, e) || (!hasFamily(e, "ww2_turret") && !hasFamily(e, "ww2_marker") && e.typeId !== "minecraft:item" &&
    !(turretFaction(turret) === "allied" && (e.typeId === "minecraft:player" || e.typeId === "ww2:ally_soldier")) &&
    !(turretFaction(turret) === "legion" && e.typeId === "ww2:legion"));
}

function muzzle(t) {
  return add(t.location, { x: 0, y: t.typeId === "ww2:aa_gun" ? 1.4 : 1.0, z: 0 });
}

/** Try to fire once. Returns true if a shot was fired. */
function fireTurret(t, dir, shooter) {
  const c = cfgFor(t);
  const now = system.currentTick;
  if ((lastFire.get(t.id) ?? -999) + c.cooldownTicks > now) return false;
  const legion = turretFaction(t) === "legion";
  let ammo = /** @type {number} */ (t.getDynamicProperty("ww2:ammo") ?? 0);
  if (!legion && ammo <= 0) {
    if (shooter?.typeId === "minecraft:player") hudLine(shooter, "turret", `§cOut of ammo - interact with ${c.ammoItem.replace("ww2:", "").replace("_", " ")} to reload`, 30);
    return false;
  }
  lastFire.set(t.id, now);
  if (!legion) t.setDynamicProperty("ww2:ammo", --ammo);
  const dim = t.dimension;
  const aa = t.typeId === "ww2:aa_gun";
  const res = hitscan(dim, muzzle(t), dir, { damage: c.damage, range: c.range, spread: aa ? 0.02 : 0.03 }, shooter ?? t, canHitFor(t),
    aa ? "minecraft:basic_smoke_particle" : "minecraft:basic_crit_particle");
  if (aa) {
    try {
      dim.spawnParticle("minecraft:large_explosion", res.point);
    } catch {}
  }
  dim.playSound(aa ? "random.explode" : "firework.blast", t.location, { volume: aa ? 0.6 : 0.9, pitch: aa ? 1.6 : 1.3 });
  if (shooter?.typeId === "minecraft:player") hudLine(shooter, "turret", `§7${aa ? "AA" : "MG"} ammo: §f${legion ? "∞" : ammo}`, 30);
  return true;
}

function nearestEnemy(t) {
  const c = cfgFor(t);
  let best, bestD = Infinity;
  const aa = t.typeId === "ww2:aa_gun";
  const opts = aa
    ? { families: ["ww2_plane"], location: t.location, maxDistance: c.range }
    : { location: t.location, maxDistance: c.range, excludeFamilies: ["ww2_turret", "ww2_marker", "inanimate"] };
  for (const e of t.dimension.getEntities(opts)) {
    if (!isEnemyOf(t, e)) continue;
    const d = dist(e.location, t.location);
    if (d < bestD) {
      bestD = d;
      best = e;
    }
  }
  return best;
}

/** Gather turrets near players (only loaded ones can act). */
function liveTurrets() {
  const seen = new Map();
  for (const p of players()) {
    for (const t of p.dimension.getEntities({ families: ["ww2_turret"], location: p.location, maxDistance: 128 })) seen.set(t.id, t);
  }
  return [...seen.values()];
}

function aiTick() {
  for (const t of liveTurrets()) {
    const r = riderOf(t);
    if (!r || r.typeId === "minecraft:player") continue;
    const target = nearestEnemy(t);
    if (!target) continue;
    const aim = add(target.location, { x: 0, y: target.typeId === "ww2:legion" || target.typeId === "minecraft:player" ? 1.0 : 0.6, z: 0 });
    const dir = norm(sub(aim, muzzle(t)));
    try {
      t.lookAt(aim);
    } catch {}
    fireTurret(t, dir, r);
  }
}

function playerFireTick() {
  for (const [id, left] of bursts) {
    const p = players().find((x) => x.id === id);
    const t = p?.getComponent("minecraft:riding")?.entityRidingOn;
    if (!p || !t || !TURRETS.includes(t.typeId) || left <= 0) {
      bursts.delete(id);
      continue;
    }
    if (fireTurret(t, p.getViewDirection(), p)) bursts.set(id, left - 1);
  }
}

export function initTurrets() {
  system.runInterval(guard("turret ai", aiTick), CONFIG.turrets.aiScanTicks);
  system.runInterval(guard("turret player fire", playerFireTick), 1);

  // Attack (left-click / tap) fires a burst: MG 6 rounds, AA 2 shells.
  world.afterEvents.playerSwingStart.subscribe(
    guard("turret trigger", (ev) => {
      if (NOT_TRIGGER.has(String(ev.swingSource))) return;
      const t = ev.player.getComponent("minecraft:riding")?.entityRidingOn;
      if (t && TURRETS.includes(t.typeId)) bursts.set(ev.player.id, t.typeId === "ww2:aa_gun" ? 2 : 6);
    })
  );

  // Reload / repair by interacting with ammo or iron instead of mounting.
  world.beforeEvents.playerInteractWithEntity.subscribe((ev) => {
    const t = ev.target;
    if (!TURRETS.includes(t.typeId)) return;
    const item = ev.itemStack?.typeId;
    const c = t.typeId === "ww2:aa_gun" ? CONFIG.turrets.aa : CONFIG.turrets.sentry;
    if (item === c.ammoItem || item === "minecraft:iron_ingot") {
      ev.cancel = true;
      const p = ev.player;
      system.run(() => {
        if (item === c.ammoItem && takeItem(p, item, 1)) {
          const a = /** @type {number} */ (t.getDynamicProperty("ww2:ammo") ?? 0) + c.ammoPerItem;
          t.setDynamicProperty("ww2:ammo", a);
          hudLine(p, "turret", `§aReloaded. Ammo: ${a}`, 40);
          p.playSound("random.click");
        } else if (item === "minecraft:iron_ingot" && takeItem(p, item, 1)) {
          const h = t.getComponent("minecraft:health");
          h?.setCurrentValue(Math.min(h.effectiveMax, h.currentValue + 15));
          hudLine(p, "turret", `§aRepaired: ${Math.round(h?.currentValue ?? 0)} HP`, 40);
          p.playSound("random.anvil_use");
        }
      });
    }
  });

  // Place turret kits.
  world.afterEvents.playerInteractWithBlock.subscribe(
    guard("turret kit", (ev) => {
      const id = ev.itemStack?.typeId;
      if (id !== "ww2:sentry_kit" && id !== "ww2:aa_kit") return;
      const p = ev.player;
      if (!takeItem(p, id, 1)) return;
      const loc = ev.block.location;
      const pos = { x: loc.x + 0.5, y: loc.y + 1, z: loc.z + 0.5 };
      const base = dist(pos, { x: 0, y: pos.y, z: 0 }) < CONFIG.world.compoundSize ? "compound" : "field";
      spawnTurret(p.dimension, id === "ww2:sentry_kit" ? "ww2:sentry" : "ww2:aa_gun", pos, "allied", base);
      if (base === "compound") {
        S.compound.turretsAlive++;
        markDirty();
      }
      p.playSound("random.anvil_use");
    })
  );

  world.afterEvents.entityDie.subscribe(
    guard("turret die", (ev) => {
      const t = ev.deadEntity;
      if (!TURRETS.includes(t.typeId)) return;
      let base, fac;
      try {
        base = t.getDynamicProperty("ww2:base");
        fac = t.getDynamicProperty("ww2:faction");
      } catch {}
      if (base === "compound") {
        S.compound.turretsAlive = Math.max(0, S.compound.turretsAlive - 1);
        markDirty();
        logEvent(`A compound ${t.typeId === "ww2:aa_gun" ? "AA gun" : "sentry"} was destroyed! Rebuild it with a kit.`, true);
      } else if (fac === "legion") {
        logEvent(`Enemy ${t.typeId === "ww2:aa_gun" ? "AA gun" : "sentry"} destroyed.`);
      }
      t.dimension.spawnParticle("minecraft:huge_explosion_emitter", t.location);
    }),
    { entityTypes: TURRETS }
  );
}

