// Versioned, chunked save system.
// All global campaign state is one JSON object kept in memory (S) and
// periodically written to world dynamic properties in <=30k-char chunks.
// Bump SCHEMA_VERSION and add a migration whenever the shape changes.
import { world, system } from "@minecraft/server";
import { CONFIG } from "../config.js";

export const SCHEMA_VERSION = 1;
const KEY_PREFIX = "ww2:state";
const CHUNK = 30000;

/** Fresh campaign state. */
export function defaultState() {
  return {
    schema: SCHEMA_VERSION,
    campaign: {
      initialized: false, // layout generated
      seed: 0,
      groundY: 64,
      compoundBuilt: false,
      gameOver: /** @type {null | "win" | "lose"} */ (null),
      startTime: 0, // world absolute time at campaign start
      lastDayProcessed: 0,
    },
    stats: { raidsRepelled: 0, outpostsCaptured: 0, planesDowned: 0, refineriesDestroyed: 0, soldiersLost: 0 },
    enemy: { progress: CONFIG.enemyNuke.startProgress, milestones: /** @type {number[]} */ ([]), nukeLaunched: false },
    compound: {
      center: { x: 0, z: 0 },
      radar: { alive: true, pos: /** @type {any} */ (null) },
      /** @type {any} */
      info: null,
      /** @type {any} */
      planesLost: null,
      /** @type {any[] | undefined} */
      rebuildQueue: undefined,
      pendingTurretDamage: 0,
      centrifuge: { dust: 0, fuel: 0, enriched: 0, progress: 0, running: false },
      still: { coal: 0, fuel: 0, progress: 0 },
      turretsAlive: 0,
    },
    /** @type {Array<any>} */
    outposts: [],
    /** @type {any} */
    capital: null,
    /** strategic records: raids, planes */
    /** @type {Array<any>} */
    records: [],
    nextId: 1,
    soldiers: { byOwner: /** @type {Record<string, number>} */ ({}), total: 0 },
    /** @type {Array<any>} */
    fallout: [],
    map: { zoom: 0, cx: 0, cz: 0 },
    /** @type {Array<{t:number,m:string}>} */
    log: [],
    timers: { raidDebt: 0, patrolDebt: 0, bombingDebt: 0, counterDebt: 0 },
    debug: { verbose: CONFIG.debug.verbose },
  };
}

// Each migration takes the state at version N and returns version N+1.
const MIGRATIONS = {
  // 1: (s) => { s.newField = ...; s.schema = 2; return s; },
};

/** In-memory state. Mutate freely, then call markDirty(). */
export let S = defaultState();
let dirty = false;

export function markDirty() {
  dirty = true;
}

/** Deep-merge saved data over defaults so new fields get defaults. */
function mergeDefaults(def, saved) {
  if (Array.isArray(def) || typeof def !== "object" || def === null) return saved === undefined ? def : saved;
  const out = { ...def };
  if (typeof saved !== "object" || saved === null) return out;
  for (const k of Object.keys(saved)) out[k] = k in def ? mergeDefaults(def[k], saved[k]) : saved[k];
  return out;
}

function readChunks(prefix) {
  const n = world.getDynamicProperty(`${prefix}:n`);
  if (typeof n !== "number") return undefined;
  let str = "";
  for (let i = 0; i < n; i++) {
    const part = world.getDynamicProperty(`${prefix}:${i}`);
    if (typeof part !== "string") return undefined;
    str += part;
  }
  return str;
}

function writeChunks(prefix, str) {
  const oldN = world.getDynamicProperty(`${prefix}:n`);
  const n = Math.max(1, Math.ceil(str.length / CHUNK));
  /** @type {Record<string, any>} */
  const values = {};
  for (let i = 0; i < n; i++) values[`${prefix}:${i}`] = str.slice(i * CHUNK, (i + 1) * CHUNK);
  values[`${prefix}:n`] = n;
  if (typeof oldN === "number") for (let i = n; i < oldN; i++) values[`${prefix}:${i}`] = undefined;
  world.setDynamicProperties(values);
}

export function loadState() {
  try {
    const raw = readChunks(KEY_PREFIX);
    if (!raw) {
      S = defaultState();
      return false;
    }
    let s = JSON.parse(raw);
    while (s.schema < SCHEMA_VERSION && MIGRATIONS[s.schema]) s = MIGRATIONS[s.schema](s);
    if (s.schema !== SCHEMA_VERSION) console.warn(`[ww2] save schema ${s.schema} != ${SCHEMA_VERSION}, merging defaults`);
    S = mergeDefaults(defaultState(), s);
    S.schema = SCHEMA_VERSION;
    return true;
  } catch (e) {
    console.warn(`[ww2] failed to load state, starting fresh: ${e}`);
    S = defaultState();
    return false;
  }
}

export function saveState(force = false) {
  if (!dirty && !force) return;
  try {
    writeChunks(KEY_PREFIX, JSON.stringify(S));
    dirty = false;
  } catch (e) {
    console.warn(`[ww2] save failed: ${e}`);
  }
}

/** Wipe everything (operator campaign reset). */
export function resetState() {
  S = defaultState();
  dirty = true;
  saveState(true);
}

// ---- Separate large blob store (terrain cache) ------------------------------
export function loadBlob(name) {
  try {
    return readChunks(`ww2:blob:${name}`);
  } catch {
    return undefined;
  }
}
export function saveBlob(name, str) {
  try {
    writeChunks(`ww2:blob:${name}`, str);
  } catch (e) {
    console.warn(`[ww2] blob save failed (${name}): ${e}`);
  }
}

export function nextId() {
  const id = S.nextId++;
  markDirty();
  return id;
}

export function startAutosave() {
  system.runInterval(() => saveState(), CONFIG.save.autosaveTicks);
}

/** In-game days elapsed since campaign start (fractional). */
export function campaignDays() {
  return Math.max(0, (world.getAbsoluteTime() - S.campaign.startTime) / 24000);
}
