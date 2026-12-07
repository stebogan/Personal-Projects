// Procedural structure builder.
// Structures are described as a list of operations in world coordinates and
// executed incrementally (block budget per tick). Work is grouped into 48x48
// tiles; each tile's chunks are loaded with a temporary ticking area before
// its operations run. This sidesteps the 64x64 .mcstructure limit entirely.
import { world, system, BlockPermutation, BlockVolume } from "@minecraft/server";
import { CONFIG } from "../config.js";
import { overworld, isLoaded } from "../core/util.js";
import { debugLog } from "../core/log.js";

const TILE = 48;
const FILL_PIECE = 16; // horizontal size of fill pieces (keeps each fill small)

/**
 * @typedef {{x:number,y:number,z:number}} V
 * @typedef {{t:"fill", a:V, b:V, block:string, states?:object, replace?:string[]}
 *   | {t:"set", p:V, block:string, states?:object}
 *   | {t:"fn", p:V, fn:(dim:import("@minecraft/server").Dimension)=>void}} Op
 */

export class Plan {
  constructor() {
    /** @type {Op[]} */
    this.ops = [];
  }
  /** Fill an axis-aligned box (inclusive). */
  fill(x1, y1, z1, x2, y2, z2, block, states, replace) {
    const a = { x: Math.min(x1, x2), y: Math.min(y1, y2), z: Math.min(z1, z2) };
    const b = { x: Math.max(x1, x2), y: Math.max(y1, y2), z: Math.max(z1, z2) };
    // Split on the WORLD chunk grid (multiples of 16), not from the box's own
    // corner: every piece then lies inside exactly one chunk column, and so
    // inside one build tile. A piece that straddles a chunk that isn't loaded
    // is rejected whole by fillBlocks, which left square holes in bases.
    const next16 = (v) => (Math.floor(v / FILL_PIECE) + 1) * FILL_PIECE;
    for (let x = a.x; x <= b.x; x = next16(x))
      for (let z = a.z; z <= b.z; z = next16(z))
        for (let y = a.y; y <= b.y; y += 32)
          this.ops.push({
            t: "fill",
            a: { x, y, z },
            b: { x: Math.min(b.x, next16(x) - 1), y: Math.min(b.y, y + 31), z: Math.min(b.z, next16(z) - 1) },
            block,
            states,
            replace,
          });
    return this;
  }
  /** Hollow walls of a box (no floor/roof). */
  walls(x1, y1, z1, x2, y2, z2, block, states) {
    this.fill(x1, y1, z1, x2, y2, z1, block, states);
    this.fill(x1, y1, z2, x2, y2, z2, block, states);
    this.fill(x1, y1, z1, x1, y2, z2, block, states);
    this.fill(x2, y1, z1, x2, y2, z2, block, states);
    return this;
  }
  set(x, y, z, block, states) {
    this.ops.push({ t: "set", p: { x, y, z }, block, states });
    return this;
  }
  /** Arbitrary callback (chests, signs, entities) executed once its tile is loaded. */
  fn(x, y, z, fn) {
    this.ops.push({ t: "fn", p: { x, y, z }, fn });
    return this;
  }
}

const permCache = new Map();
function perm(block, states) {
  const key = states ? block + JSON.stringify(states) : block;
  let p = permCache.get(key);
  if (!p) {
    p = BlockPermutation.resolve(block, states);
    permCache.set(key, p);
  }
  return p;
}

function opAnchor(op) {
  return op.t === "fill" ? op.a : op.p;
}
function opCost(op) {
  if (op.t !== "fill") return 1;
  return (op.b.x - op.a.x + 1) * (op.b.y - op.a.y + 1) * (op.b.z - op.a.z + 1) / 64;
}

/** @returns {boolean} true if the operation was applied */
function applyOp(dim, op) {
  try {
    if (op.t === "fill") {
      const opts = op.replace ? { blockFilter: { includeTypes: op.replace } } : undefined;
      dim.fillBlocks(new BlockVolume(op.a, op.b), perm(op.block, op.states), opts);
    } else if (op.t === "set") {
      dim.setBlockPermutation(op.p, perm(op.block, op.states));
    } else {
      op.fn(dim);
    }
    return true;
  } catch (e) {
    debugLog(`build op failed ${op.t} @${JSON.stringify(opAnchor(op))}: ${e}`);
    return false;
  }
}

let areaCounter = 0;

/** Make sure a tile's chunks are loaded; returns a cleanup function. */
async function loadTile(dim, x0, z0, yHint) {
  const probe = [
    { x: x0, y: yHint, z: z0 },
    { x: x0 + TILE - 1, y: yHint, z: z0 },
    { x: x0, y: yHint, z: z0 + TILE - 1 },
    { x: x0 + TILE - 1, y: yHint, z: z0 + TILE - 1 },
  ];
  const mgr = world.tickingAreaManager;
  const id = `ww2:build_${areaCounter++}`;
  const opts = { dimension: dim, from: { x: x0, y: yHint, z: z0 }, to: { x: x0 + TILE - 1, y: yHint, z: z0 + TILE - 1 } };
  // Always hold a ticking area while building a tile (even if a player is
  // nearby right now, they might walk away mid-tile). Wait for capacity.
  for (let i = 0; i < 600 && !mgr.hasCapacity(opts); i++) {
    if (i > 30 && probe.every((p) => isLoaded(dim, p))) return () => {};
    await system.waitTicks(20);
  }
  try {
    await mgr.createTickingArea(id, opts);
  } catch (e) {
    debugLog(`ticking area failed: ${e}`);
    // Fall back to waiting until a player loads it.
    for (let i = 0; i < 1200 && !probe.every((p) => isLoaded(dim, p)); i++) await system.waitTicks(20);
    return () => {};
  }
  await system.waitTicks(2);
  return () => {
    try {
      mgr.removeTickingArea(id);
    } catch {}
  };
}

let running = Promise.resolve();

/**
 * Execute a plan. Builds are serialized (one at a time) to keep Realms happy.
 * @param {string} name
 * @param {Plan} plan
 * @returns {Promise<void>}
 */
export function build(name, plan) {
  running = running.then(() => runPlan(name, plan)).catch((e) => console.warn(`[ww2] build ${name} failed: ${e}`));
  return running;
}

async function runPlan(name, plan) {
  const dim = overworld();
  // Group ops by tile, preserving order inside a tile. "fn" ops run after
  // blocks of all tiles so containers/entities find finished buildings.
  const tiles = new Map();
  const late = [];
  for (const op of plan.ops) {
    if (op.t === "fn") {
      late.push(op);
      continue;
    }
    const a = opAnchor(op);
    const key = `${Math.floor(a.x / TILE)},${Math.floor(a.z / TILE)}`;
    if (!tiles.has(key)) tiles.set(key, []);
    tiles.get(key).push(op);
  }
  for (const op of late) {
    const a = op.p;
    const key = `${Math.floor(a.x / TILE)},${Math.floor(a.z / TILE)}`;
    if (!tiles.has(key)) tiles.set(key, []);
  }
  const budget = CONFIG.world.buildOpsPerTick;
  debugLog(`build ${name}: ${plan.ops.length} ops in ${tiles.size} tiles`);
  /** @type {Op[]} */
  const failed = [];
  const runTiles = async (pickOps) => {
    for (const [key, ops] of tiles) {
      const todo = pickOps(key, ops);
      if (!todo.length) continue;
      const [tx, tz] = key.split(",").map(Number);
      const yHint = opAnchor(todo[0]).y;
      const release = await loadTile(dim, tx * TILE, tz * TILE, Math.max(-60, Math.min(300, yHint)));
      let spent = 0;
      for (const op of todo) {
        if (!applyOp(dim, op)) failed.push(op);
        spent += opCost(op);
        if (spent >= budget) {
          spent = 0;
          await system.waitTicks(1);
        }
      }
      release();
      await system.waitTicks(1);
    }
  };
  await runTiles((_k, ops) => ops);
  await runTiles((key) =>
    late.filter((op) => `${Math.floor(op.p.x / TILE)},${Math.floor(op.p.z / TILE)}` === key)
  );
  // Retry anything that failed (e.g. a chunk that was still loading), in order.
  for (let attempt = 0; attempt < 2 && failed.length; attempt++) {
    const again = failed.splice(0);
    const byTile = new Map();
    for (const op of again) {
      const a = opAnchor(op);
      const key = `${Math.floor(a.x / TILE)},${Math.floor(a.z / TILE)}`;
      if (!byTile.has(key)) byTile.set(key, []);
      byTile.get(key).push(op);
    }
    for (const [key, ops] of byTile) {
      const [tx, tz] = key.split(",").map(Number);
      const release = await loadTile(dim, tx * TILE, tz * TILE, Math.max(-60, Math.min(300, opAnchor(ops[0]).y)));
      await system.waitTicks(10);
      for (const op of ops) if (!applyOp(dim, op)) failed.push(op);
      release();
    }
  }
  if (failed.length) console.warn(`[ww2] build ${name}: ${failed.length} operation(s) could not be applied`);
  debugLog(`build ${name}: done`);
}

/** Load the chunks around a point (single tile) and run fn there. */
export async function withLoaded(x, y, z, fn) {
  const dim = overworld();
  const x0 = Math.floor(x / TILE) * TILE;
  const z0 = Math.floor(z / TILE) * TILE;
  const release = await loadTile(dim, x0, z0, y);
  try {
    return fn(dim);
  } finally {
    release();
  }
}

/** Ground height at x,z (first solid, non-foliage block from the top), chunk must be loaded. */
export function groundAt(dim, x, z) {
  try {
    let b = dim.getTopmostBlock({ x, z });
    for (let i = 0; i < 40 && b; i++) {
      const id = b.typeId;
      if (id.includes("leaves") || id.includes("log") || id.includes("grass") && !id.includes("grass_block") ||
          id.includes("flower") || id.includes("snow_layer") || id.includes("vine") || id === "minecraft:air") {
        b = b.below();
        continue;
      }
      return { y: b.location.y, water: id.includes("water") || id.includes("ice") };
    }
  } catch {}
  return undefined;
}

/** Median ground level of a square footprint (samples a grid). */
export function medianGround(dim, cx, cz, half) {
  const ys = [];
  let water = 0;
  for (let dx = -half; dx <= half; dx += Math.max(4, Math.floor(half / 4)))
    for (let dz = -half; dz <= half; dz += Math.max(4, Math.floor(half / 4))) {
      const g = groundAt(dim, cx + dx, cz + dz);
      if (g) {
        ys.push(g.y);
        if (g.water) water++;
      }
    }
  if (!ys.length) return { y: 64, water: false };
  ys.sort((a, b) => a - b);
  return { y: Math.max(ys[Math.floor(ys.length / 2)], 62), water: water > ys.length / 2 };
}
