// Aircraft (§11). Simple, stable arcade flight model driven by script:
//   W / S (movement input) = throttle up / down
//   look direction          = steer (yaw + pitch, rate-limited)
//   attack (left-click/tap) = fire a burst (fighter) / drop a bomb (bomber)
//   (JUMP is not used: Bedrock dismounts riders who press jump on a vehicle)
//   sneak                   = bail out (parachute)
// Planes need runway speed to take off and a gentle, slow touchdown to land.
import { world, system, ButtonState, InputButton, EntityDamageCause } from "@minecraft/server";
import { ActionFormData } from "@minecraft/server-ui";
import { CONFIG } from "../config.js";
import { S, markDirty } from "../core/state.js";
import { logEvent } from "../core/log.js";
import { guard, alive, players, add, scale, rotToDir, wrapDeg, clamp, dist, takeItem, takeCost, costText,
  overworld, isLoaded } from "../core/util.js";
import { hudLine } from "../core/hud.js";
import { hitscan } from "../combat/guns.js";
import { dropBomb } from "../combat/explosives.js";
import { onInteract } from "../core/interact.js";
import { onEnemyPlaneDowned } from "../strategic/sim.js";

export const PLANES = ["ww2:fighter", "ww2:bomber", "ww2:nuke_bomber"];
const A = CONFIG.aircraft;
const FUEL_MAX = A.fuelSeconds * 20;
const PASSABLE = ["grass", "fern", "flower", "torch", "sapling", "vine", "snow_layer", "carpet", "rail", "button", "lever",
  "sign", "banner", "ladder", "lantern", "bush", "dandelion", "poppy", "tulip", "orchid", "allium", "bluet", "daisy", "lily"];

function isSolid(dim, pos) {
  try {
    const b = dim.getBlock({ x: Math.floor(pos.x), y: Math.floor(pos.y), z: Math.floor(pos.z) });
    if (!b || b.isAir || b.isLiquid) return false;
    const t = b.typeId;
    return !PASSABLE.some((k) => t.includes(k)) || t.includes("grass_block");
  } catch {
    return false;
  }
}
function isWater(dim, pos) {
  try {
    return !!dim.getBlock({ x: Math.floor(pos.x), y: Math.floor(pos.y), z: Math.floor(pos.z) })?.isLiquid;
  } catch {
    return false;
  }
}

/** Blocks between pos and the ground (or water) below, up to maxDepth. */
function heightAboveGround(dim, pos, maxDepth = 24) {
  for (let d = 0; d <= maxDepth; d++) {
    const p = { x: pos.x, y: pos.y - d - 0.01, z: pos.z };
    if (isSolid(dim, p) || isWater(dim, p)) return pos.y - Math.floor(p.y) - 1;
  }
  return Infinity;
}

/** In-memory flight state for planes that are currently simulated. */
const active = new Map(); // id -> {e, speed, yaw, pitch, airborne, ai?: rec}
/** Swings that count as "pull the trigger" (not placing/using/interacting). */
const NOT_TRIGGER = new Set(["Build", "Interact", "DropItem", "Event", "UseItem", "ThrownItem"]);
const bursts = new Map(); // playerId -> shots left in the current burst
const lastShot = new Map();
const nukeConfirm = new Map();

function kind(e) {
  return e.typeId === "ww2:fighter" ? "fighter" : "bomber";
}
function faction(e) {
  return e.getDynamicProperty("ww2:faction") === "legion" ? "legion" : "allied";
}

export function spawnPlane(dim, type, pos, fac, baseId, yaw = 0) {
  try {
    if (baseId !== undefined && dim.getEntities({ type, location: pos, maxDistance: 2 }).length) return undefined;
    const e = dim.spawnEntity(type, pos, { initialPersistence: true, initialRotation: yaw });
    e.triggerEvent(fac === "legion" ? "ww2:set_legion" : "ww2:set_allied");
    e.setDynamicProperty("ww2:faction", fac);
    if (baseId !== undefined) e.setDynamicProperty("ww2:base", baseId);
    e.setDynamicProperty("ww2:fuel", FUEL_MAX);
    e.setDynamicProperty("ww2:ammo", type === "ww2:fighter" ? A.fighterAmmo : 0);
    e.setDynamicProperty("ww2:bombs", type === "ww2:fighter" ? 0 : A.bomberBombs);
    return e;
  } catch (err) {
    console.warn(`[ww2] spawnPlane: ${err}`);
    return undefined;
  }
}

/** Spawn an enemy AI plane for a strategic record. */
export function spawnAIPlane(rec) {
  const dim = overworld();
  const type = rec.type === "nuke" ? "ww2:nuke_bomber" : rec.type === "bomber" ? "ww2:bomber" : "ww2:fighter";
  const y = Math.max(rec.y ?? 0, (S.campaign.groundY ?? 64) + 45);
  const e = spawnPlane(dim, type, { x: rec.x, y, z: rec.z }, "legion", undefined, rec.heading ?? 0);
  if (!e) return undefined;
  e.setDynamicProperty("ww2:base", rec.home);
  e.setDynamicProperty("ww2:record", rec.id);
  e.triggerEvent("ww2:takeoff");
  try {
    e.getComponent("minecraft:health")?.setCurrentValue(Math.max(1, rec.hp));
  } catch {}
  active.set(e.id, { e, speed: rec.type === "nuke" ? 1.1 : 1.5, yaw: rec.heading ?? 0, pitch: 0, airborne: true, ai: rec });
  return e;
}

export function planeEntityFor(rec) {
  if (!rec.entityId) return undefined;
  const st = active.get(rec.entityId);
  if (st && alive(st.e)) return st.e;
  const e = world.getEntity(rec.entityId);
  return alive(e) ? e : undefined;
}

export function alliedPlaneMarkers() {
  const out = [];
  for (const st of active.values()) {
    if (st.ai || !alive(st.e)) continue;
    out.push({ x: st.e.location.x, z: st.e.location.z, yaw: st.yaw });
  }
  return out;
}

function pilotOf(e) {
  try {
    const r = e.getComponent("minecraft:rideable")?.getRiders() ?? [];
    return /** @type {import("@minecraft/server").Player|undefined} */ (r.find((x) => x.typeId === "minecraft:player"));
  } catch {
    return undefined;
  }
}

function parachute(p) {
  try {
    p.addEffect("slow_falling", A.parachuteSeconds * 20, { amplifier: 0, showParticles: false });
    p.onScreenDisplay.setTitle("§fParachute deployed", { subtitle: "", fadeInDuration: 5, stayDuration: 30, fadeOutDuration: 10 });
  } catch {}
}

function crash(st, reason) {
  const e = st.e;
  const p = pilotOf(e);
  if (p) {
    try {
      e.getComponent("minecraft:rideable")?.ejectRider(p);
    } catch {}
    parachute(p);
    p.sendMessage(`§c${reason}`);
  }
  const loc = e.location;
  const dim = e.dimension;
  active.delete(e.id);
  // An AI plane that crashes is gone for good: end its strategic record too.
  if (st.ai && S.records.includes(st.ai)) onEnemyPlaneDowned(st.ai, "a crash");
  try {
    e.applyDamage(9999, { cause: EntityDamageCause.flyIntoWall });
  } catch {}
  try {
    if (e.isValid) e.kill();
  } catch {}
  try {
    dim.createExplosion(loc, 3, { breaksBlocks: false, causesFire: true });
  } catch {}
}

// ---------------------------------------------------------------------------
// Flight model
// ---------------------------------------------------------------------------
function flyStep(st, input) {
  const e = st.e;
  const dim = e.dimension;
  const k = kind(e);
  const maxSpeed = A.maxSpeed[k] ?? 1.6;
  let fuel = /** @type {number} */ (e.getDynamicProperty("ww2:fuel") ?? 0);

  // throttle
  if (fuel > 0) st.speed = clamp(st.speed + input.throttle * A.accel, 0, maxSpeed);
  else st.speed = Math.max(st.airborne ? A.stallSpeed * 0.9 : 0, st.speed - A.accel * 0.5);
  // rolling on the ground without throttle: the plane slows down by itself
  if (!st.airborne && input.throttle <= 0) st.speed = Math.max(0, st.speed - A.groundFriction);
  if (st.speed > 0.05 && fuel > 0) {
    fuel -= 1;
    e.setDynamicProperty("ww2:fuel", fuel);
    if (fuel === 20 * 20) hudLine(input.pilot ?? e, "fuel", "§cLOW FUEL", 60);
  }

  // steering
  const dy = wrapDeg(input.yaw - st.yaw);
  st.yaw = wrapDeg(st.yaw + clamp(dy, -A.turnRateDeg, A.turnRateDeg));
  let wantPitch = clamp(input.pitch, -45, 60);
  if (!st.airborne) wantPitch = Math.min(0, wantPitch);
  if (fuel <= 0 && st.airborne) wantPitch = Math.max(wantPitch, 12); // glide
  st.pitch += clamp(wantPitch - st.pitch, -A.turnRateDeg, A.turnRateDeg);

  const pos = e.location;
  let next;
  if (!st.airborne) {
    // taxi
    const dir = rotToDir(0, st.yaw);
    next = add(pos, scale(dir, st.speed));
    if (isSolid(dim, { x: next.x, y: pos.y + 0.2, z: next.z })) {
      st.speed = 0;
      next = pos;
    }
    // stay on the ground
    if (!isSolid(dim, { x: next.x, y: next.y - 0.2, z: next.z })) next.y -= 0.4;
    if (st.speed >= A.takeoffSpeed && st.pitch < -5) {
      st.airborne = true;
      e.triggerEvent("ww2:takeoff");
      next.y += 0.6;
    }
  } else {
    let dir = rotToDir(st.pitch, st.yaw);
    let v = scale(dir, st.speed);
    if (st.speed < A.stallSpeed) {
      v.y -= (A.stallSpeed - st.speed) * 0.8 + 0.05; // stall: sink
      st.pitch = Math.min(30, st.pitch + 1);
    }
    // Landing assist: low and slow enough, the sink rate is limited (flare).
    const agl = heightAboveGround(dim, pos);
    st.agl = agl;
    // (only for a reasonable approach: it can't save a dive)
    if (agl <= A.landingAssistHeight && st.speed <= A.safeLandingSpeed * A.hardLandingFactor &&
        v.y < -A.maxSinkRate * 0.8 && v.y >= -A.maxSinkRate * 2) {
      v.y = -A.maxSinkRate * 0.8;
    }
    next = add(pos, v);
    if (next.y > 310) next.y = 310;
    // Wall check: straight ahead at body height (not at the wheels, where a
    // normal descent would always "hit" the runway in front of it).
    const hdir = rotToDir(0, st.yaw);
    const reach = st.speed * 1.5 + 1.2;
    const hitFront = [0.8, 1.6].some((h) => isSolid(dim, { x: pos.x + hdir.x * reach, y: pos.y + h, z: pos.z + hdir.z * reach }));
    const below = { x: next.x, y: next.y - 0.05, z: next.z };
    const onWater = isWater(dim, below);
    const ground = isSolid(dim, below) || onWater;
    if (hitFront) {
      crash(st, "You flew into terrain!");
      return false;
    }
    if (ground) {
      const sink = Math.max(0, -v.y);
      const f = A.hardLandingFactor;
      const soft = st.speed <= A.safeLandingSpeed && sink <= A.maxSinkRate;
      const hard = st.speed <= A.safeLandingSpeed * f && sink <= A.maxSinkRate * f;
      if (onWater || !hard) {
        crash(st, onWater ? "Ditched in the water!" : `Crash landing - ${st.speed > A.safeLandingSpeed * f ? "far too fast" : "descending too steeply"}!`);
        return false;
      }
      st.airborne = false;
      e.triggerEvent("ww2:land");
      next.y = Math.floor(below.y) + 1;
      st.pitch = 0;
      const p = input.pilot;
      if (soft) {
        if (p) hudLine(p, "flight", "§aTouchdown.", 40);
      } else {
        const h = e.getComponent("minecraft:health");
        try {
          // (planes ignore "fall" damage in their JSON, so use "contact")
          e.applyDamage(Math.max(1, (h?.effectiveMax ?? 60) * A.hardLandingDamage), { cause: EntityDamageCause.contact });
        } catch {}
        dim.playSound("random.anvil_land", e.location, { pitch: 0.6 });
        if (p) hudLine(p, "flight", "§6Hard landing! The plane took damage.", 60);
      }
    }
  }
  // Velocity-based movement keeps riders seated and lets the engine
  // interpolate smoothly on clients (teleporting every tick does neither).
  try {
    e.clearVelocity();
    e.applyImpulse({ x: next.x - pos.x, y: next.y - pos.y, z: next.z - pos.z });
    e.setRotation({ x: st.pitch, y: st.yaw });
  } catch {
    return false;
  }
  return true;
}

function gauges(st, p) {
  const e = st.e;
  const fuel = /** @type {number} */ (e.getDynamicProperty("ww2:fuel") ?? 0);
  const fuelPct = Math.round((fuel / FUEL_MAX) * 100);
  const alt = Math.round(e.location.y - (S.campaign.groundY ?? 64));
  const spd = Math.round(st.speed * 20 * 3.6);
  let wpn;
  if (kind(e) === "fighter") wpn = `guns ${e.getDynamicProperty("ww2:ammo") ?? 0}`;
  else wpn = e.getDynamicProperty("ww2:nuke") ? "§e☢ ATOMIC BOMB ARMED§r" : `bombs ${e.getDynamicProperty("ww2:bombs") ?? 0}`;
  const state = st.airborne ? (st.speed < A.stallSpeed ? "§cSTALL§r" : "airborne") : st.speed >= A.takeoffSpeed ? "§apull up to take off§r" : "taxi";
  hudLine(p, "flight", `§7${spd} km/h  alt ${alt}  fuel ${fuelPct < 20 ? "§c" : ""}${fuelPct}%§7  ${wpn}§7  [${state}§7]`, 6);
  // Landing guidance when close to the ground
  if (st.airborne && (st.agl ?? Infinity) <= 15) {
    const kmh = (v) => Math.round(v * 20 * 3.6);
    const okSpeed = st.speed <= A.safeLandingSpeed;
    const sinkNow = Math.max(0, Math.sin((st.pitch * Math.PI) / 180) * st.speed);
    const okSink = sinkNow <= A.maxSinkRate || (st.agl ?? 99) <= A.landingAssistHeight;
    hudLine(p, "landing", `§fLANDING  ${okSpeed ? "§a" : "§c"}speed ${spd}/${kmh(A.safeLandingSpeed)} km/h  ${okSink ? "§adescent OK" : "§cdescent too steep"}§7  height ${Math.round(st.agl)}`, 6);
  }
}

function fireGuns(st, shooter) {
  const e = st.e;
  const now = system.currentTick;
  if ((lastShot.get(e.id) ?? -99) + A.gunCooldownTicks > now) return false;
  const legion = faction(e) === "legion";
  let ammo = /** @type {number} */ (e.getDynamicProperty("ww2:ammo") ?? 0);
  if (!legion && ammo <= 0) {
    if (shooter?.typeId === "minecraft:player") hudLine(shooter, "flight", "§cGuns empty - land on a refuel pad", 30);
    return false;
  }
  lastShot.set(e.id, now);
  if (!legion) e.setDynamicProperty("ww2:ammo", ammo - 1);
  const dir = rotToDir(st.pitch, st.yaw);
  const origin = add(e.location, add(scale(dir, 2.2), { x: 0, y: 0.6, z: 0 }));
  hitscan(e.dimension, origin, dir, { damage: A.gunDamage, range: A.gunRange, spread: 0.02 }, shooter ?? e, (t) => {
    if (t.id === e.id || t.typeId === "ww2:map_marker") return false;
    const enemyFac = legion ? "allied" : "legion";
    if (t.typeId === "minecraft:player") return legion;
    if (t.typeId === "ww2:ally_soldier") return legion;
    if (t.typeId === "ww2:legion") return !legion;
    if (t.typeId === "ww2:nuke_bomber") return !legion;
    try {
      return t.getDynamicProperty("ww2:faction") === enemyFac;
    } catch {
      return false;
    }
  });
  e.dimension.playSound("firework.blast", e.location, { volume: 0.7, pitch: 1.6 });
  return true;
}

function releaseBomb(st, p) {
  const e = st.e;
  const dim = e.dimension;
  if (!st.airborne) {
    // dropping on the ground would blow up your own plane
    if (p) hudLine(p, "flight", "§cTake off before dropping bombs", 30);
    return;
  }
  const v = scale(rotToDir(0, st.yaw), st.speed * 0.6);
  const at = add(e.location, { x: 0, y: -2.5, z: 0 });
  if (isSolid(dim, at)) {
    if (p) hudLine(p, "flight", "§cToo low to drop safely - climb", 30);
    return;
  }
  if (e.getDynamicProperty("ww2:nuke")) {
    const now = system.currentTick;
    if (p && (nukeConfirm.get(p.id) ?? -999) < now - 30) {
      nukeConfirm.set(p.id, now);
      hudLine(p, "nuke", "§e§lAttack again to release the ATOMIC BOMB", 30);
      return;
    }
    e.setDynamicProperty("ww2:nuke", false);
    dropBomb(dim, at, v, true, p);
    logEvent(`${p?.name ?? "A bomber"} released the atomic bomb!`, true);
    return;
  }
  const n = /** @type {number} */ (e.getDynamicProperty("ww2:bombs") ?? 0);
  if (n <= 0 && faction(e) !== "legion") {
    if (p) hudLine(p, "flight", "§cNo bombs left - land on a refuel pad", 30);
    return;
  }
  if (faction(e) !== "legion") e.setDynamicProperty("ww2:bombs", n - 1);
  dropBomb(dim, at, v, false, p ?? e);
  dim.playSound("random.bow", e.location, { pitch: 0.5 });
}

function playerTick() {
  // register planes that have a pilot
  for (const p of players()) {
    const m = p.getComponent("minecraft:riding")?.entityRidingOn;
    if (!m || !PLANES.includes(m.typeId) || active.has(m.id)) continue;
    const r = m.getRotation();
    active.set(m.id, { e: m, speed: 0, yaw: r.y, pitch: 0, airborne: !m.isOnGround && !isSolid(m.dimension, add(m.location, { x: 0, y: -0.5, z: 0 })) });
    hudLine(p, "help", "§7W/S throttle · look to steer · ATTACK fire/drop bomb · sneak = bail out", 120);
  }
  for (const [id, st] of active) {
    if (!alive(st.e)) {
      active.delete(id);
      continue;
    }
    if (st.ai) {
      aiStep(st);
      continue;
    }
    const p = pilotOf(st.e);
    if (!p) {
      // abandoned: glide down / stop
      if (st.airborne) {
        flyStep(st, { throttle: -1, yaw: st.yaw, pitch: 25, pilot: undefined });
      } else if (st.speed > 0.01) {
        flyStep(st, { throttle: -1, yaw: st.yaw, pitch: 0, pilot: undefined });
      } else active.delete(id);
      continue;
    }
    const mv = p.inputInfo.getMovementVector();
    const rot = p.getRotation();
    if (!flyStep(st, { throttle: mv.y, yaw: rot.y, pitch: rot.x, pilot: p })) continue;
    gauges(st, p);
    const burst = bursts.get(p.id) ?? 0;
    if (burst > 0 && kind(st.e) === "fighter" && fireGuns(st, p)) bursts.set(p.id, burst - 1);
    if (!st.airborne && st.speed < 0.05) resupply(st, p);
  }
}

// ---------------------------------------------------------------------------
// Enemy AI planes
// ---------------------------------------------------------------------------
function aiTarget(rec) {
  if (rec.mission === "escort") {
    const lead = S.records.find((r) => r.id === rec.escortOf);
    if (lead) return { x: lead.x + 15, z: lead.z };
  }
  if (rec.phase === "back") {
    const home = rec.home === "capital" ? S.capital : S.outposts.find((o) => o.id === rec.home);
    if (home) return { x: home.x, z: home.z };
  }
  if (rec.mission === "patrol") return { x: rec.tx, z: rec.tz };
  return { x: 0, z: 0 };
}

function aiStep(st) {
  const e = st.e;
  const rec = st.ai;
  if (!S.records.includes(rec)) {
    active.delete(e.id);
    try {
      e.remove();
    } catch {}
    return;
  }
  const cruise = (S.campaign.groundY ?? 64) + 45;
  let target = aiTarget(rec);
  let ty = cruise;
  let shoot = undefined;
  // fighters hunt nearby allied pilots, otherwise strafe players on the ground
  if (rec.type === "fighter") {
    let best, bd = 140;
    for (const p of players()) {
      const d = dist(p.location, e.location);
      if (d < bd) {
        bd = d;
        best = p;
      }
    }
    if (best) {
      target = { x: best.location.x, z: best.location.z };
      ty = best.location.y + (best.getComponent("minecraft:riding") ? 0 : 10);
      shoot = best;
    }
  }
  const dx = target.x - e.location.x, dz = target.z - e.location.z;
  const yaw = Math.atan2(-dx, dz) * 180 / Math.PI;
  const horiz = Math.hypot(dx, dz);
  const pitch = clamp(-Math.atan2(ty - e.location.y, Math.max(horiz, 1)) * 180 / Math.PI, -30, 30);
  if (!flyStep(st, { throttle: 1, yaw, pitch, pilot: undefined })) return;
  rec.heading = st.yaw;
  if (shoot && dist(shoot.location, e.location) < A.gunRange) {
    const dir = rotToDir(st.pitch, st.yaw);
    const to = { x: shoot.location.x - e.location.x, y: shoot.location.y - e.location.y, z: shoot.location.z - e.location.z };
    const l = Math.hypot(to.x, to.y, to.z) || 1;
    const cos = (dir.x * to.x + dir.y * to.y + dir.z * to.z) / l;
    if (cos > 0.96) fireGuns(st, e);
  }
  // bombing run over the compound
  if ((rec.mission === "bomb" || rec.mission === "nuke") && rec.phase !== "back" && horiz < 14) {
    if (rec.mission === "nuke") {
      dropBomb(e.dimension, add(e.location, { x: 0, y: -1.5, z: 0 }), { x: 0, y: -0.2, z: 0 }, true, e);
      rec.phase = "back";
      logEvent("The Legion nuke bomber has released its bomb over the compound!", true);
    } else if (rec.bombs > 0 && system.currentTick % 8 === 0) {
      rec.bombs--;
      releaseBomb(st, undefined);
      if (rec.bombs <= 0) rec.phase = "back";
    }
  }
}

// ---------------------------------------------------------------------------
// Refuel / rearm / load / rebuild
// ---------------------------------------------------------------------------
const lastResupply = new Map();
function resupply(st, p) {
  const e = st.e;
  const now = system.currentTick;
  if ((lastResupply.get(e.id) ?? -999) + 40 > now) return;
  lastResupply.set(e.id, now);
  const dim = e.dimension;
  const under = dim.getBlock({ x: Math.floor(e.location.x), y: Math.floor(e.location.y) - 1, z: Math.floor(e.location.z) });
  if (under?.typeId !== "ww2:refuel_pad") return;
  const msgs = [];
  for (let dx = -6; dx <= 6; dx++)
    for (let dz = -6; dz <= 6; dz++)
      for (let dy = -1; dy <= 1; dy++) {
        const b = dim.getBlock({ x: Math.floor(e.location.x) + dx, y: Math.floor(e.location.y) + dy, z: Math.floor(e.location.z) + dz });
        if (b?.typeId !== "minecraft:chest") continue;
        const inv = b.getComponent("minecraft:inventory")?.container;
        if (!inv) continue;
        for (let i = 0; i < inv.size; i++) {
          const it = inv.getItem(i);
          if (!it) continue;
          let used = 0;
          if (it.typeId === "ww2:plane_fuel") {
            let fuel = /** @type {number} */ (e.getDynamicProperty("ww2:fuel") ?? 0);
            while (used < it.amount && fuel < FUEL_MAX * 0.95) {
              fuel = Math.min(FUEL_MAX, fuel + FUEL_MAX / 4);
              used++;
            }
            if (used) {
              e.setDynamicProperty("ww2:fuel", fuel);
              msgs.push(`fuel ${Math.round((fuel / FUEL_MAX) * 100)}%`);
            }
          } else if (it.typeId === "ww2:mg_belt" && kind(e) === "fighter") {
            let ammo = /** @type {number} */ (e.getDynamicProperty("ww2:ammo") ?? 0);
            while (used < it.amount && ammo < A.fighterAmmo) {
              ammo = Math.min(A.fighterAmmo, ammo + 100);
              used++;
            }
            if (used) {
              e.setDynamicProperty("ww2:ammo", ammo);
              msgs.push(`ammo ${ammo}`);
            }
          } else if (it.typeId === "ww2:aircraft_bomb" && kind(e) === "bomber") {
            let n = /** @type {number} */ (e.getDynamicProperty("ww2:bombs") ?? 0);
            while (used < it.amount && n < A.bomberBombs) {
              n++;
              used++;
            }
            if (used) {
              e.setDynamicProperty("ww2:bombs", n);
              msgs.push(`bombs ${n}`);
            }
          }
          if (used) {
            if (used >= it.amount) inv.setItem(i, undefined);
            else {
              it.amount -= used;
              inv.setItem(i, it);
            }
          }
        }
      }
  if (msgs.length) {
    hudLine(p, "resupply", `§aResupplied: ${msgs.join(", ")}`, 60);
    dim.playSound("random.anvil_use", e.location, { pitch: 1.4 });
  }
}

function loadByHand(player, plane, item) {
  if (item === "ww2:nuke") {
    if (plane.typeId !== "ww2:bomber") {
      hudLine(player, "plane", "§cThe atomic bomb only fits in a bomber.", 60);
      return true;
    }
    if (takeItem(player, item, 1)) {
      plane.setDynamicProperty("ww2:nuke", true);
      hudLine(player, "plane", "§e☢ Atomic bomb loaded. Fly to the Legion capital.", 100);
      logEvent(`${player.name} loaded the atomic bomb onto a bomber.`, true);
    }
    return true;
  }
  if (item === "ww2:plane_fuel" && takeItem(player, item, 1)) {
    const f = Math.min(FUEL_MAX, /** @type {number} */ (plane.getDynamicProperty("ww2:fuel") ?? 0) + FUEL_MAX / 4);
    plane.setDynamicProperty("ww2:fuel", f);
    hudLine(player, "plane", `§aFuel ${Math.round((f / FUEL_MAX) * 100)}%`, 40);
    return true;
  }
  if (item === "ww2:aircraft_bomb" && plane.typeId === "ww2:bomber" && takeItem(player, item, 1)) {
    const n = Math.min(A.bomberBombs, /** @type {number} */ (plane.getDynamicProperty("ww2:bombs") ?? 0) + 1);
    plane.setDynamicProperty("ww2:bombs", n);
    hudLine(player, "plane", `§aBombs ${n}`, 40);
    return true;
  }
  if (item === "ww2:mg_belt" && plane.typeId === "ww2:fighter" && takeItem(player, item, 1)) {
    const n = Math.min(A.fighterAmmo, /** @type {number} */ (plane.getDynamicProperty("ww2:ammo") ?? 0) + 100);
    plane.setDynamicProperty("ww2:ammo", n);
    hudLine(player, "plane", `§aAmmo ${n}`, 40);
    return true;
  }
  return false;
}

/** Hangar console: rebuild destroyed planes. */
async function hangarMenu(player, block) {
  const lost = S.compound.planesLost ?? (S.compound.planesLost = { fighter: 0, bomber: 0 });
  const q = S.compound.rebuildQueue ?? (S.compound.rebuildQueue = []);
  const f = new ActionFormData()
    .title("Hangar")
    .body(`Destroyed planes awaiting rebuild: fighter ${lost.fighter}, bomber ${lost.bomber}\n` +
      `In production: ${q.map((x) => `${x.type} (${Math.max(0, Math.ceil((x.ready - world.getAbsoluteTime()) / 20))}s)`).join(", ") || "none"}`)
    .button(`Rebuild fighter\n§7${costText(A.rebuildCost.fighter)}`)
    .button(`Rebuild bomber\n§7${costText(A.rebuildCost.bomber)}`);
  let r;
  for (let i = 0; i < 10; i++) {
    r = await f.show(player);
    if (r.cancelationReason !== "UserBusy") break;
    await system.waitTicks(10);
  }
  if (!r || r.canceled || r.selection === undefined) return;
  const type = r.selection === 0 ? "fighter" : "bomber";
  if (lost[type] <= 0) {
    player.sendMessage(`§7No ${type} needs rebuilding.`);
    return;
  }
  if (!takeCost(player, A.rebuildCost[type])) {
    player.sendMessage(`§cMissing materials: ${costText(A.rebuildCost[type])}`);
    return;
  }
  lost[type]--;
  q.push({ type, ready: world.getAbsoluteTime() + A.rebuildTicks, at: { x: block.location.x - 6, y: block.location.y, z: block.location.z - 10 } });
  markDirty();
  player.sendMessage(`§aThe ground crew starts building a new ${type}.`);
}

function rebuildTick() {
  const q = S.compound.rebuildQueue;
  if (!q?.length) return;
  const now = world.getAbsoluteTime();
  const dim = overworld();
  for (const job of [...q]) {
    if (job.ready > now || !isLoaded(dim, job.at)) continue;
    spawnPlane(dim, `ww2:${job.type}`, { x: job.at.x + 0.5, y: job.at.y, z: job.at.z + 0.5 }, "allied", "compound", 180);
    q.splice(q.indexOf(job), 1);
    logEvent(`A new ${job.type} has rolled out of the hangar.`, true);
    markDirty();
  }
}

export function initPlanes() {
  system.runInterval(guard("flight", playerTick), 1);
  system.runInterval(guard("rebuild", rebuildTick), 100);

  // Attack (left-click / tap) is the trigger: a burst of guns or one bomb.
  world.afterEvents.playerSwingStart.subscribe(
    guard("plane trigger", (ev) => {
      if (NOT_TRIGGER.has(String(ev.swingSource))) return;
      const m = ev.player.getComponent("minecraft:riding")?.entityRidingOn;
      const st = m ? active.get(m.id) : undefined;
      if (!st || !m) return;
      if (kind(m) === "fighter") bursts.set(ev.player.id, 5);
      else releaseBomb(st, ev.player);
    })
  );
  // Bail out: leaving a flying plane deploys the parachute.
  world.afterEvents.playerButtonInput.subscribe(
    guard("bail out", (ev) => {
      if (ev.newButtonState !== ButtonState.Pressed) return;
      const p = ev.player;
      system.runTimeout(() => {
        for (const st of active.values()) {
          if (st.ai || !st.airborne) continue;
          if (dist(st.e.location, p.location) < 6 && !p.getComponent("minecraft:riding")) parachute(p);
        }
      }, 2);
    }),
    { buttons: [InputButton.Sneak] }
  );

  world.beforeEvents.playerInteractWithEntity.subscribe((ev) => {
    if (!PLANES.includes(ev.target.typeId)) return;
    const item = ev.itemStack?.typeId;
    if (!item || !["ww2:nuke", "ww2:plane_fuel", "ww2:aircraft_bomb", "ww2:mg_belt"].includes(item)) {
      if (faction(ev.target) === "legion" && ev.target.getDynamicProperty("ww2:record") !== undefined) ev.cancel = true;
      return;
    }
    ev.cancel = true;
    const p = ev.player, plane = ev.target;
    system.run(() => loadByHand(p, plane, item));
  });

  world.afterEvents.entityDie.subscribe(
    guard("plane die", (ev) => {
      const e = ev.deadEntity;
      const loc = e.location;
      active.delete(e.id);
      let fac, rid, base;
      try {
        fac = e.getDynamicProperty("ww2:faction");
        rid = e.getDynamicProperty("ww2:record");
        base = e.getDynamicProperty("ww2:base");
      } catch {}
      try {
        e.dimension.spawnParticle("minecraft:huge_explosion_emitter", loc);
      } catch {}
      if (typeof rid === "number") {
        const rec = S.records.find((r) => r.id === rid);
        const killer = ev.damageSource?.damagingEntity;
        const by = killer?.typeId === "minecraft:player" ? /** @type {any} */ (killer).name : killer?.typeId === "ww2:aa_gun" ? "AA fire" : "Allied forces";
        if (rec) onEnemyPlaneDowned(rec, by);
      } else if (fac !== "legion" && base === "compound") {
        const lost = S.compound.planesLost ?? (S.compound.planesLost = { fighter: 0, bomber: 0 });
        lost[e.typeId === "ww2:fighter" ? "fighter" : "bomber"]++;
        markDirty();
        logEvent(`An Allied ${e.typeId === "ww2:fighter" ? "fighter" : "bomber"} was lost. Rebuild it at the hangar console.`, true);
      }
    }),
    { entityTypes: PLANES }
  );

  onInteract("ww2:hangar_console", (p, b) => hangarMenu(p, b).catch((e) => console.warn(e)));
}

/** Internals exposed for the Node smoke test only. */
export const __test = { flyStep, active };
