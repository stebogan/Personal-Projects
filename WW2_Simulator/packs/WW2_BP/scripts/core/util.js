// Small math / world helpers shared by every module.
import { world, system, ItemStack } from "@minecraft/server";

/** @typedef {{x:number,y:number,z:number}} Vec3 */

export const v3 = (x, y, z) => ({ x, y, z });
export const add = (a, b) => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });
export const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
export const scale = (a, s) => ({ x: a.x * s, y: a.y * s, z: a.z * s });
export const len = (a) => Math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
export const norm = (a) => {
  const l = len(a) || 1;
  return { x: a.x / l, y: a.y / l, z: a.z / l };
};
export const dist = (a, b) => len(sub(a, b));
export const dist2D = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);
export const floorV = (a) => ({ x: Math.floor(a.x), y: Math.floor(a.y), z: Math.floor(a.z) });
export const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export const randRange = (lo, hi) => lo + Math.random() * (hi - lo);
export const randInt = (lo, hi) => Math.floor(randRange(lo, hi + 1));
export const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];

/** Minecraft yaw (degrees) -> unit XZ direction. */
export function yawToDir(yawDeg) {
  const r = (yawDeg * Math.PI) / 180;
  return { x: -Math.sin(r), y: 0, z: Math.cos(r) };
}
/** Direction -> Minecraft yaw in degrees. */
export function dirToYaw(d) {
  return (Math.atan2(-d.x, d.z) * 180) / Math.PI;
}
/** Pitch/yaw (degrees, MC convention: +pitch looks down) -> unit vector. */
export function rotToDir(pitchDeg, yawDeg) {
  const p = (pitchDeg * Math.PI) / 180;
  const y = (yawDeg * Math.PI) / 180;
  return { x: -Math.sin(y) * Math.cos(p), y: -Math.sin(p), z: Math.cos(y) * Math.cos(p) };
}
export function wrapDeg(a) {
  a = a % 360;
  if (a > 180) a -= 360;
  if (a < -180) a += 360;
  return a;
}

/** Small deterministic PRNG (mulberry32) so campaign layout is reproducible from a seed. */
export function makeRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const overworld = () => world.getDimension("overworld");

/** True if this location's chunk is loaded (never throws). */
export function isLoaded(dim, loc) {
  try {
    return dim.isChunkLoaded(loc);
  } catch {
    return false;
  }
}

export function safeGetBlock(dim, loc) {
  try {
    return dim.getBlock(loc);
  } catch {
    return undefined;
  }
}

/** Is the entity reference still usable? */
export function alive(e) {
  try {
    return !!e && e.isValid;
  } catch {
    return false;
  }
}

/** Players currently online. */
export const players = () => world.getAllPlayers();

export function nearestPlayerDist(loc) {
  let best = Infinity;
  for (const p of players()) {
    if (p.dimension.id !== "minecraft:overworld") continue;
    const d = dist2D(p.location, loc);
    if (d < best) best = d;
  }
  return best;
}

export function isOperator(player) {
  try {
    // PlayerPermissionLevel.Operator = 2, CommandPermissionLevel.GameDirectors = 1
    return player.playerPermissionLevel >= 2 || player.commandPermissionLevel >= 1;
  } catch {
    return false;
  }
}

/** Count items of a type across a player's inventory. */
export function countItem(player, typeId) {
  const inv = player.getComponent("minecraft:inventory")?.container;
  if (!inv) return 0;
  let n = 0;
  for (let i = 0; i < inv.size; i++) {
    const it = inv.getItem(i);
    if (it && it.typeId === typeId) n += it.amount;
  }
  return n;
}

/** Remove up to `amount` items of a type. Returns how many were removed. */
export function takeItem(player, typeId, amount) {
  const inv = player.getComponent("minecraft:inventory")?.container;
  if (!inv) return 0;
  let left = amount;
  for (let i = 0; i < inv.size && left > 0; i++) {
    const it = inv.getItem(i);
    if (!it || it.typeId !== typeId) continue;
    const take = Math.min(left, it.amount);
    left -= take;
    if (take >= it.amount) inv.setItem(i, undefined);
    else {
      it.amount -= take;
      inv.setItem(i, it);
    }
  }
  return amount - left;
}

/** Check and take a whole recipe {typeId: count}. All or nothing. */
export function takeCost(player, cost) {
  for (const [id, n] of Object.entries(cost)) if (countItem(player, id) < n) return false;
  for (const [id, n] of Object.entries(cost)) takeItem(player, id, n);
  return true;
}
export function costText(cost) {
  return Object.entries(cost)
    .map(([id, n]) => `${n}x ${prettyId(id)}`)
    .join(", ");
}
export function prettyId(id) {
  return id
    .replace(/^.*:/, "")
    .split("_")
    .map((w) => w[0].toUpperCase() + w.slice(1))
    .join(" ");
}

/** Give items; overflow is dropped at the player's feet. */
export function giveItem(player, typeId, amount = 1) {
  const inv = player.getComponent("minecraft:inventory")?.container;
  let left = amount;
  while (left > 0) {
    const stack = new ItemStack(typeId, 1);
    const n = Math.min(left, stack.maxAmount);
    stack.amount = n;
    left -= n;
    const rest = inv ? inv.addItem(stack) : stack;
    if (rest) player.dimension.spawnItem(rest, player.location);
  }
}

/** Item currently held in main hand. */
export function heldItem(player) {
  const inv = player.getComponent("minecraft:inventory")?.container;
  return inv?.getItem(player.selectedSlotIndex);
}

/** Run fn inside try/catch so one bad tick never kills the whole loop. */
export function guard(label, fn) {
  return (...args) => {
    try {
      return fn(...args);
    } catch (e) {
      console.warn(`[ww2] ${label}: ${e}${e?.stack ? "\n" + e.stack : ""}`);
    }
  };
}

/** Schedule fn every `ticks` with error isolation. */
export function every(ticks, label, fn) {
  return system.runInterval(guard(label, fn), ticks);
}

export function fmtPct(n) {
  return `${n.toFixed(1)}%`;
}
