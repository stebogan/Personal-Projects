// Minimal fake of @minecraft/server: enough to execute the add-on's logic in Node.
export const stats = { fills: 0, fillBlocks: 0, sets: 0, spawns: {}, errors: [], maxFill: 0, tickingAreas: 0, sounds: 0 };
const props = new Map();
let absTime = 1000;
let tick = 0;
const intervals = [];
const timeouts = [];
const startupSubs = [];
const worldLoadSubs = [];
const subs = {};
export const captured = { blockComponents: {}, commands: [], enums: {}, subs };

function signal(name) {
  return { subscribe(cb) { (subs[name] ??= []).push(cb); return cb; }, unsubscribe() {} };
}
const eventsProxy = (prefix) => new Proxy({}, { get: (_t, k) => (k === "worldLoad" ? { subscribe: (cb) => worldLoadSubs.push(cb) } : signal(prefix + String(k))) });

const ID = (s) => s;
const VALID_Y = (y) => y >= -64 && y <= 319;

class FakeBlock {
  constructor(dim, loc, typeId = "minecraft:grass_block") { this.dimension = dim; this.location = loc; this.typeId = typeId; this.isAir = false; this.isLiquid = false; this.isValid = true; }
  get x() { return this.location.x; } get y() { return this.location.y; } get z() { return this.location.z; }
  below() { return new FakeBlock(this.dimension, { ...this.location, y: this.location.y - 1 }, "minecraft:dirt"); }
  above() { const b = new FakeBlock(this.dimension, { ...this.location, y: this.location.y + 1 }, "minecraft:air"); b.isAir = true; return b; }
  center() { return { x: this.location.x + 0.5, y: this.location.y + 0.5, z: this.location.z + 0.5 }; }
  setType(t) { stats.sets++; this.typeId = t; }
  setPermutation() { stats.sets++; }
  getComponent(id) {
    if (id === "minecraft:inventory") {
      const items = new Array(27);
      return { container: { size: 27, getItem: (i) => items[i], setItem: (i, it) => { items[i] = it; }, addItem: () => undefined } };
    }
    if (id === "minecraft:sign") return { setText: (t) => { if (typeof t !== "string") throw new Error("sign text"); } };
    return undefined;
  }
}

let entityCounter = 0;
export class FakeEntity {
  constructor(dim, typeId, loc) {
    this.dimension = dim; this.typeId = typeId; this.location = { ...loc }; this.id = String(++entityCounter); this.isValid = true;
    this.props = new Map(); this.dprops = new Map(); this.nameTag = ""; this.isOnGround = true; this.isSneaking = false;
    this.events = [];
  }
  setProperty(k, v) { if (typeof v !== "number" && typeof v !== "boolean" && typeof v !== "string") throw new Error(`bad prop ${k}`); this.props.set(k, v); }
  getProperty(k) { return this.props.get(k); }
  setDynamicProperty(k, v) { this.dprops.set(k, v); }
  getDynamicProperty(k) { return this.dprops.get(k); }
  triggerEvent(e) { this.events.push(e); }
  getComponent(id) {
    if (id === "minecraft:health") return { currentValue: 20, effectiveMax: 20, setCurrentValue() { return true; } };
    if (id === "minecraft:type_family") return { hasTypeFamily: () => false, getTypeFamilies: () => [] };
    if (id === "minecraft:rideable") return { getRiders: () => [], ejectRider() {}, addRider: () => true };
    if (id === "minecraft:tameable") return { tame: () => true };
    return undefined;
  }
  teleport(l) { this.location = { ...l }; }
  remove() { this.isValid = false; }
  kill() { if (!this.isValid) return false; this.isValid = false; emit("after.entityDie", { deadEntity: this, damageSource: {} }); return true; }
  applyDamage(n) { if (n >= 500) this.kill(); return true; }
  applyImpulse(v) { this.location = { x: this.location.x + v.x, y: this.location.y + v.y, z: this.location.z + v.z }; }
  clearVelocity() {} setRotation() {} lookAt() {}
  getRotation() { return { x: 0, y: 0 }; }
  getViewDirection() { return { x: 0, y: 0, z: 1 }; }
  getHeadLocation() { return { ...this.location, y: this.location.y + 1.6 }; }
  addEffect() {} addTag() { return true; } removeTag() { return true; } hasTag() { return false; }
}

export class FakePlayer extends FakeEntity {
  constructor(dim, loc) {
    super(dim, "minecraft:player", loc);
    this.name = "Tester"; this.selectedSlotIndex = 0; this.playerPermissionLevel = 2; this.commandPermissionLevel = 1;
    const items = new Array(36);
    this._inv = { size: 36, getItem: (i) => items[i], setItem: (i, it) => { items[i] = it; }, addItem: (it) => { const i = items.findIndex((x) => !x); if (i < 0) return it; items[i] = it; return undefined; } };
    this.inputInfo = { getMovementVector: () => ({ x: 0, y: 1 }), getButtonState: () => "Released" };
    this.camera = { setFov() {}, clear() {}, fade() {} };
    this.onScreenDisplay = { setActionBar(t) { if (typeof t !== "string") throw new Error("actionbar"); }, setTitle() {} };
    this.messages = [];
  }
  getComponent(id) {
    if (id === "minecraft:inventory") return { container: this._inv };
    if (id === "minecraft:equippable") return { getEquipment: () => undefined };
    if (id === "minecraft:riding") return undefined;
    return super.getComponent(id);
  }
  sendMessage(m) { this.messages.push(m); }
  playSound() { stats.sounds++; }
  getGameMode() { return "Survival"; }
  setSpawnPoint() {} startItemCooldown() {} runCommand() { return { successCount: 1 }; }
  getEntitiesFromViewDirection() { return []; }
}

const entities = [];
// Chunk loading model: chunks are loaded within 4 chunks of a player or inside
// an active ticking area. Block writes into unloaded chunks throw, like the game.
const tickingAreas = new Map(); // id -> Set(chunkKey)
const ck = (x, z) => `${Math.floor(x / 16)},${Math.floor(z / 16)}`;
export function chunkLoaded(x, z) {
  const key = ck(x, z);
  for (const set of tickingAreas.values()) if (set.has(key)) return true;
  const cx = Math.floor(x / 16), cz = Math.floor(z / 16);
  return players.some((p) => Math.abs(Math.floor(p.location.x / 16) - cx) <= 4 && Math.abs(Math.floor(p.location.z / 16) - cz) <= 4);
}
function requireLoaded(from, to = from) {
  const x0 = Math.min(from.x, to.x), x1 = Math.max(from.x, to.x), z0 = Math.min(from.z, to.z), z1 = Math.max(from.z, to.z);
  for (let x = Math.floor(x0 / 16) * 16; x <= x1; x += 16)
    for (let z = Math.floor(z0 / 16) * 16; z <= z1; z += 16)
      if (!chunkLoaded(x, z)) { stats.unloadedWrites++; if (process.env.SMOKE_TRACE) console.log(new Error("unloaded").stack.split("\n").slice(2, 6).join("\n")); throw new Error(`LocationInUnloadedChunkError ${x},${z}`); }
}
stats.unloadedWrites = 0;
export const fakeDim = {
  id: "minecraft:overworld",
  isChunkLoaded: (loc) => chunkLoaded(loc.x, loc.z),
  getBlock: (loc) => {
    requireLoaded(loc);
    const b = new FakeBlock(fakeDim, { x: Math.floor(loc.x), y: Math.floor(loc.y), z: Math.floor(loc.z) }, loc.y >= 71 ? "minecraft:air" : "minecraft:stone");
    b.isAir = loc.y >= 71;
    return b;
  },
  getTopmostBlock: (xz) => (requireLoaded({ x: xz.x, z: xz.z }), new FakeBlock(fakeDim, { x: xz.x, y: 70, z: xz.z }, Math.abs(xz.x) > 900 ? "minecraft:water" : "minecraft:grass_block")),
  fillBlocks(vol, perm, opts) {
    const { from, to } = vol;
    requireLoaded(from, to);
    for (const v of [from, to]) if (!VALID_Y(v.y)) stats.errors.push(`fill out of world y=${v.y}`);
    const n = (Math.abs(to.x - from.x) + 1) * (Math.abs(to.y - from.y) + 1) * (Math.abs(to.z - from.z) + 1);
    if (n > 32768) stats.errors.push(`fill too large: ${n}`);
    stats.maxFill = Math.max(stats.maxFill, n); stats.fills++; stats.fillBlocks += n;
    if (stats.fillLog) stats.fillLog.push({ from: { ...from }, to: { ...to } });
    if (!perm || (typeof perm !== "string" && !perm.id)) stats.errors.push("fill without permutation");
    return {};
  },
  setBlockPermutation(loc, perm) {
    requireLoaded(loc); if (!VALID_Y(loc.y)) stats.errors.push(`set out of world ${loc.y}`); stats.sets++; },
  setBlockType(loc, t) {
    requireLoaded(loc); if (typeof t !== "string") stats.errors.push("setBlockType non-string"); stats.sets++; },
  spawnEntity(type, loc, opts) {
    if (!type.startsWith("ww2:") && !type.startsWith("minecraft:")) throw new Error("bad entity " + type);
    stats.spawns[type] = (stats.spawns[type] ?? 0) + 1;
    const e = new FakeEntity(fakeDim, type, loc); entities.push(e); return e;
  },
  spawnItem() { return new FakeEntity(fakeDim, "minecraft:item", { x: 0, y: 0, z: 0 }); },
  getEntities: (opts = {}) => entities.filter((e) => e.isValid && (!opts.type || e.typeId === opts.type) &&
    (!opts.location || Math.hypot(e.location.x - opts.location.x, e.location.z - opts.location.z) <= (opts.maxDistance ?? 1e9))),
  getPlayers: () => [],
  getEntitiesFromRay: () => [], getBlockFromRay: () => undefined,
  spawnParticle(id) { if (!id.startsWith("minecraft:")) stats.errors.push("particle " + id); },
  playSound() { stats.sounds++; },
  createExplosion: () => true,
  runCommand: () => ({ successCount: 1 }),
};

const players = [];
export function addPlayer(loc) { const p = new FakePlayer(fakeDim, loc); players.push(p); entities.push(p); return p; }

export const world = {
  seed: "12345",
  afterEvents: eventsProxy("after."),
  beforeEvents: eventsProxy("before."),
  getDimension: () => fakeDim,
  getAllPlayers: () => players,
  getPlayers: () => players,
  getAbsoluteTime: () => absTime,
  getDynamicProperty: (k) => props.get(k),
  setDynamicProperty: (k, v) => { if (v === undefined) props.delete(k); else props.set(k, v); },
  setDynamicProperties: (o) => { for (const [k, v] of Object.entries(o)) { if (typeof v === "string" && v.length > 32767) stats.errors.push(`dyn prop too long ${k}`); if (v === undefined) props.delete(k); else props.set(k, v); } },
  getDynamicPropertyTotalByteCount: () => [...props.values()].reduce((a, v) => a + String(v).length, 0),
  getEntity: (id) => entities.find((e) => e.id === id && e.isValid),
  setDefaultSpawnLocation() {},
  sendMessage(m) { if (typeof m !== "string") stats.errors.push("world.sendMessage non-string"); },
  tickingAreaManager: {
    hasCapacity: () => true, hasTickingArea: () => false,
    createTickingArea: async (id, o) => {
      stats.tickingAreas++;
      const set = new Set();
      for (let x = Math.floor(Math.min(o.from.x, o.to.x) / 16) * 16; x <= Math.max(o.from.x, o.to.x); x += 16)
        for (let z = Math.floor(Math.min(o.from.z, o.to.z) / 16) * 16; z <= Math.max(o.from.z, o.to.z); z += 16) set.add(ck(x, z));
      tickingAreas.set(id, set);
    },
    removeTickingArea(id) { tickingAreas.delete(typeof id === "string" ? id : id.identifier); },
    getAllTickingAreas: () => [],
  },
};

export const system = {
  get currentTick() { return tick; },
  beforeEvents: { startup: { subscribe: (cb) => startupSubs.push(cb) }, shutdown: { subscribe() {} } },
  afterEvents: eventsProxy("system."),
  runInterval(cb, n = 1) { intervals.push({ cb, n }); return intervals.length; },
  runTimeout(cb, n = 1) { timeouts.push({ cb, at: tick + n }); return -1; },
  run(cb) { timeouts.push({ cb, at: tick }); return -1; },
  clearRun(id) { if (intervals[id - 1]) intervals[id - 1].cb = () => {}; },
  runJob(gen) { const job = { gen }; intervals.push({ cb: () => { if (!job.done) { job.done = gen.next().done; } }, n: 1 }); return 1; },
  clearJob() {},
  waitTicks: (n) => new Promise((r) => timeouts.push({ cb: r, at: tick + n })),
};

/** Drive the simulation. */
export async function runTicks(n) {
  for (let i = 0; i < n; i++) {
    tick++; absTime++;
    for (const it of intervals) if (tick % it.n === 0) { try { it.cb(); } catch (e) { stats.errors.push(`interval: ${e.stack}`); } }
    const due = timeouts.filter((t) => t.at <= tick);
    for (const t of due) { timeouts.splice(timeouts.indexOf(t), 1); try { t.cb(); } catch (e) { stats.errors.push(`timeout: ${e.stack}`); } }
    if (due.length) await new Promise((r) => setImmediate(r));
    else if (i % 50 === 0) await new Promise((r) => setImmediate(r));
  }
}
export function fireStartup() {
  const blockComponentRegistry = { registerCustomComponent: (n, c) => { captured.blockComponents[n] = c; } };
  const customCommandRegistry = { registerEnum: (n, v) => { captured.enums[n] = v; }, registerCommand: (c, cb) => { captured.commands.push({ c, cb }); } };
  for (const cb of startupSubs) cb({ blockComponentRegistry, customCommandRegistry, itemComponentRegistry: { registerCustomComponent() {} } });
}
export function fireWorldLoad() { for (const cb of worldLoadSubs) cb({}); }
export function emit(name, ev) { for (const cb of subs[name] ?? []) cb(ev); }

export class ItemStack {
  constructor(typeId, amount = 1) { this.typeId = typeId; this.amount = amount; this.maxAmount = 64; }
}
export const BlockPermutation = { resolve: (id, states) => { if (!id.includes(":")) throw new Error("bad block " + id); return { id, states }; } };
export class BlockVolume { constructor(from, to) { this.from = from; this.to = to; } }
export const ButtonState = { Pressed: "Pressed", Released: "Released" };
export const InputButton = { Jump: "Jump", Sneak: "Sneak" };
export const GameMode = { Creative: "Creative", Survival: "Survival" };
export const EntityDamageCause = new Proxy({}, { get: (_t, k) => String(k) });
export const CommandPermissionLevel = { Any: 0, GameDirectors: 1, Admin: 2 };
export const CustomCommandParamType = new Proxy({}, { get: (_t, k) => String(k) });
export const CustomCommandStatus = { Success: 0, Failure: 1 };
export { ID };
