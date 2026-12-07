// The War Room live map table (§10.2).
// Terrain layer: sampled top blocks cached per 32x32 cell, drawn with concrete
// (inside radar coverage) or terracotta (seen earlier, outside coverage).
// Marker layer: flat icon entities floating over the table, moved every few ticks.
import { world, system } from "@minecraft/server";
import { ActionFormData } from "@minecraft/server-ui";
import { CONFIG } from "../config.js";
import { S, markDirty, loadBlob, saveBlob } from "../core/state.js";
import { guard, overworld, isLoaded, players, dist2D, alive } from "../core/util.js";
import { onInteract } from "../core/interact.js";
import { radarSites, inRadar } from "../strategic/sim.js";
import { alliedPlaneMarkers } from "../aircraft/planes.js";
import { enemyRatePerDay, centrifugeRunning, enrichmentSpeed } from "../refinery/nukerace.js";

// ---------------------------------------------------------------------------
// Terrain cache
// ---------------------------------------------------------------------------
const CELL = CONFIG.map.blocksPerCell;
const EXT = CONFIG.map.cacheExtent;
const N = Math.ceil((2 * EXT) / CELL);
let cache = "0".repeat(N * N).split("");
let cacheDirty = false;

const PALETTE = {
  0: ["minecraft:black_concrete", "minecraft:black_concrete"],
  w: ["minecraft:blue_concrete", "minecraft:blue_terracotta"],
  s: ["minecraft:smooth_sandstone", "minecraft:yellow_terracotta"],
  g: ["minecraft:lime_concrete", "minecraft:lime_terracotta"],
  f: ["minecraft:green_concrete", "minecraft:green_terracotta"],
  m: ["minecraft:light_gray_concrete", "minecraft:light_gray_terracotta"],
  n: ["minecraft:white_concrete", "minecraft:white_terracotta"],
  r: ["minecraft:orange_concrete", "minecraft:orange_terracotta"],
  p: ["minecraft:brown_concrete", "minecraft:brown_terracotta"],
  b: ["minecraft:gray_concrete", "minecraft:gray_terracotta"],
  l: ["minecraft:red_concrete", "minecraft:red_terracotta"],
};

function classify(id) {
  const t = id.replace("minecraft:", "");
  if (t.includes("lava")) return "l";
  if (t.includes("water") || t === "kelp" || t.includes("seagrass")) return "w";
  if (t.includes("ice") || t.includes("snow") || t.includes("powder")) return "n";
  if (t.includes("leaves") || t.includes("log") || t === "podzol" || t.includes("bamboo") || t.includes("mushroom_block")) return "f";
  if (t.includes("red_sand") || t.includes("terracotta")) return "r";
  if (t.includes("sand") || t === "clay") return "s";
  if (t.includes("mud") || t.includes("mangrove") || t.includes("lily")) return "p";
  if (t.includes("concrete") || t.includes("brick") || t.includes("planks") || t.includes("_block") && !t.includes("grass") ||
      t.startsWith("ww2:") || t.includes("polished") || t.includes("slab") || t.includes("wool") || t.includes("fence")) return "b";
  if (t.includes("grass") || t.includes("dirt") || t.includes("moss") || t.includes("mycelium") || t.includes("farmland") ||
      t.includes("flower") || t.includes("fern")) return "g";
  if (t.includes("stone") || t.includes("andesite") || t.includes("diorite") || t.includes("granite") || t.includes("gravel") ||
      t.includes("deepslate") || t.includes("tuff") || t.includes("calcite") || t.includes("ore")) return "m";
  return "g";
}

function cellIndex(x, z) {
  const i = Math.floor((x + EXT) / CELL), j = Math.floor((z + EXT) / CELL);
  if (i < 0 || j < 0 || i >= N || j >= N) return -1;
  return j * N + i;
}
function cellCenter(idx) {
  const i = idx % N, j = Math.floor(idx / N);
  return { x: -EXT + i * CELL + CELL / 2, z: -EXT + j * CELL + CELL / 2 };
}

function sampleCell(dim, idx) {
  const c = cellCenter(idx);
  const loc = { x: Math.floor(c.x), y: 64, z: Math.floor(c.z) };
  if (!isLoaded(dim, loc)) return false;
  try {
    const top = dim.getTopmostBlock({ x: loc.x, z: loc.z });
    if (!top) return false;
    const cat = classify(top.typeId);
    if (cache[idx] !== cat) {
      cache[idx] = cat;
      cacheDirty = true;
    }
    return true;
  } catch {
    return false;
  }
}

/** Sample around every player (their chunks are loaded anyway). */
function surveyPlayers() {
  const dim = overworld();
  for (const p of players()) {
    if (p.dimension.id !== "minecraft:overworld") continue;
    for (let dx = -3; dx <= 3; dx++)
      for (let dz = -3; dz <= 3; dz++) {
        const idx = cellIndex(p.location.x + dx * CELL, p.location.z + dz * CELL);
        if (idx >= 0 && (cache[idx] === "0" || Math.random() < 0.05)) sampleCell(dim, idx);
      }
  }
}

/** Background radar sweep: load one unknown cell inside coverage at a time. */
let surveyBusy = false;
async function radarSurvey() {
  if (surveyBusy || !CONFIG.radar.survey.enabled || players().length === 0) return;
  const sites = radarSites();
  if (!sites.length) return;
  let best = -1, bestD = Infinity;
  const R = CONFIG.radar.radius;
  for (const s of sites) {
    for (let x = s.x - R; x <= s.x + R; x += CELL)
      for (let z = s.z - R; z <= s.z + R; z += CELL) {
        const d = Math.hypot(x - s.x, z - s.z);
        if (d > R || d >= bestD) continue;
        const idx = cellIndex(x, z);
        if (idx >= 0 && cache[idx] === "0") {
          best = idx;
          bestD = d;
        }
      }
  }
  if (best < 0) return;
  surveyBusy = true;
  const dim = overworld();
  const c = cellCenter(best);
  const id = "ww2:survey";
  try {
    const mgr = world.tickingAreaManager;
    const opts = { dimension: dim, from: { x: c.x - 1, y: 64, z: c.z - 1 }, to: { x: c.x + 1, y: 64, z: c.z + 1 } };
    if (mgr.hasCapacity(opts) && !mgr.hasTickingArea(id)) {
      await mgr.createTickingArea(id, opts);
      await system.waitTicks(2);
      if (!sampleCell(dim, best)) cache[best] = "g"; // couldn't read: mark land so we don't retry forever
      mgr.removeTickingArea(id);
    }
  } catch {
    try {
      world.tickingAreaManager.removeTickingArea(id);
    } catch {}
  }
  surveyBusy = false;
}

function saveCache() {
  if (!cacheDirty) return;
  saveBlob("terrain", cache.join(""));
  cacheDirty = false;
}
function loadCache() {
  const s = loadBlob("terrain");
  if (s && s.length === N * N) cache = s.split("");
}

// ---------------------------------------------------------------------------
// Table rendering
// ---------------------------------------------------------------------------
const TS = CONFIG.map.tableSize;
/** @type {string[]} */
let shown = new Array(TS * TS).fill("");

function viewScale() {
  return CONFIG.map.zoomLevels[S.map.zoom] ?? CONFIG.map.zoomLevels[0];
}
/** Table cell -> world point. */
function tableToWorld(i, j) {
  const s = viewScale();
  return { x: S.map.cx + (i - TS / 2 + 0.5) * s, z: S.map.cz + (j - TS / 2 + 0.5) * s };
}
/** World point -> fractional table coords (may be off-table). */
function worldToTable(x, z) {
  const s = viewScale();
  return { u: (x - S.map.cx) / s + TS / 2, v: (z - S.map.cz) / s + TS / 2 };
}

function hqLoaded() {
  const o = S.compound.info?.mapOrigin;
  if (!o) return false;
  const dim = overworld();
  return isLoaded(dim, o) && isLoaded(dim, { x: o.x + TS - 1, y: o.y, z: o.z + TS - 1 }) &&
    players().some((p) => dist2D(p.location, { x: o.x + TS / 2, z: o.z + TS / 2 }) < 96);
}

let renderJob = -1;
function* renderTerrain() {
  const o = S.compound.info.mapOrigin;
  const dim = overworld();
  const sites = radarSites();
  const R2 = CONFIG.radar.radius * CONFIG.radar.radius;
  let changes = 0;
  for (let j = 0; j < TS; j++) {
    for (let i = 0; i < TS; i++) {
      const w = tableToWorld(i, j);
      const idx = cellIndex(w.x, w.z);
      const cat = idx >= 0 ? cache[idx] : "0";
      const covered = sites.some((s) => (s.x - w.x) ** 2 + (s.z - w.z) ** 2 <= R2);
      const want = PALETTE[cat]?.[covered ? 0 : 1] ?? PALETTE[0][0];
      const k = j * TS + i;
      if (shown[k] !== want) {
        try {
          dim.setBlockType({ x: o.x + i, y: o.y, z: o.z + j }, want);
          shown[k] = want;
        } catch {}
        if (++changes % CONFIG.map.terrainBlocksPerTick === 0) yield;
      }
    }
    if (j % 8 === 0) {
      yield;
      // everyone left the HQ mid-redraw: stop, the next pass picks up from here
      if (!hqLoaded()) {
        renderJob = -1;
        return;
      }
    }
  }
  renderJob = -1;
}

function terrainTick() {
  if (renderJob >= 0 || !hqLoaded()) return;
  renderJob = system.runJob(renderTerrain());
}

// ---------------------------------------------------------------------------
// Markers
// ---------------------------------------------------------------------------
const ICON = { player: 0, squad: 1, raid: 2, outpost_enemy: 3, outpost_allied: 4, outpost_known: 5, capital: 6, plane_allied: 7,
  plane_enemy: 8, radar_allied: 9, radar_enemy: 10, nuke_bomber: 11, compound: 12 };
/** @type {import("@minecraft/server").Entity[]} */
let pool = [];
let flash = false;

function collectMarkers() {
  /** @type {any[]} */
  const list = [];
  list.push({ x: 0, z: 0, icon: ICON.compound, size: 2 });
  for (const s of radarSites()) list.push({ x: s.x, z: s.z, icon: ICON.radar_allied, size: 1 });
  const bases = S.capital ? [...S.outposts, S.capital] : S.outposts;
  for (const b of bases) {
    const live = inRadar(b);
    if (live && !b.discovered) {
      b.discovered = true;
      markDirty();
    }
    if (!b.discovered) continue;
    if (b.id === "capital") {
      list.push({ x: b.x, z: b.z, icon: ICON.capital, size: 3 });
    } else if (b.owner === "allied") list.push({ x: b.x, z: b.z, icon: ICON.outpost_allied, size: 2 });
    else list.push({ x: b.x, z: b.z, icon: live ? ICON.outpost_enemy : ICON.outpost_known, size: 2 });
    if (b.owner === "legion" && b.radar && b.radarAlive && live) list.push({ x: b.radar.x, z: b.radar.z, icon: ICON.radar_enemy, size: 1 });
  }
  for (const r of S.records) {
    if (!inRadar(r)) continue;
    if (r.kind === "raid") list.push({ x: r.x, z: r.z, icon: ICON.raid, size: r.strength >= 12 ? 3 : r.strength >= 6 ? 2 : 1 });
    else if (r.type === "nuke") {
      if (flash) list.push({ x: r.x, z: r.z, icon: ICON.nuke_bomber, size: 3, yaw: r.heading ?? 0 });
    } else list.push({ x: r.x, z: r.z, icon: ICON.plane_enemy, size: 1, yaw: r.heading ?? 0 });
  }
  for (const p of alliedPlaneMarkers()) list.push({ x: p.x, z: p.z, icon: ICON.plane_allied, size: 1, yaw: p.yaw });
  for (const p of players()) {
    if (p.dimension.id !== "minecraft:overworld") continue;
    list.push({ x: p.location.x, z: p.location.z, icon: ICON.player, size: 1, yaw: p.getRotation().y });
    const squad = p.dimension.getEntities({ type: "ww2:ally_soldier", location: p.location, maxDistance: 64 })
      .filter((s) => s.getDynamicProperty("ww2:owner") === p.id);
    if (squad.length) {
      const sx = squad.reduce((a, s) => a + s.location.x, 0) / squad.length;
      const sz = squad.reduce((a, s) => a + s.location.z, 0) / squad.length;
      list.push({ x: sx + 6, z: sz + 6, icon: ICON.squad, size: squad.length >= 5 ? 2 : 1 });
    }
  }
  return list.slice(0, CONFIG.map.maxMarkers);
}

function markerTick() {
  if (!hqLoaded()) return;
  flash = !flash;
  const o = S.compound.info.mapOrigin;
  const dim = overworld();
  if (!pool.length) {
    // adopt markers left from a previous session
    pool = dim.getEntities({ type: "ww2:map_marker", location: { x: o.x + TS / 2, y: o.y, z: o.z + TS / 2 }, maxDistance: TS });
  }
  pool = pool.filter((e) => alive(e));
  const markers = collectMarkers().filter((m) => {
    const t = worldToTable(m.x, m.z);
    m.u = t.u;
    m.v = t.v;
    return t.u >= 0.3 && t.v >= 0.3 && t.u <= TS - 0.3 && t.v <= TS - 0.3;
  });
  const parkY = o.y - 3; // hidden inside the floor
  for (let k = 0; k < Math.max(markers.length, pool.length); k++) {
    const m = markers[k];
    let e = pool[k];
    if (!e && m) {
      try {
        e = dim.spawnEntity("ww2:map_marker", { x: o.x + m.u, y: o.y + 1.01, z: o.z + m.v });
        pool.push(e);
      } catch {
        continue;
      }
    }
    if (!e) continue;
    try {
      if (!m) {
        if (e.location.y > parkY + 0.5) e.teleport({ x: o.x + TS / 2, y: parkY, z: o.z + TS / 2 });
        continue;
      }
      if (e.getProperty("ww2:icon") !== m.icon) e.setProperty("ww2:icon", m.icon);
      if (e.getProperty("ww2:size") !== m.size) e.setProperty("ww2:size", m.size);
      e.teleport({ x: o.x + m.u, y: o.y + 1.01 + (m.icon === ICON.player ? 0.02 : 0) + k * 0.001, z: o.z + m.v }, { rotation: { x: 0, y: m.yaw ?? 0 } });
    } catch {}
  }
}

// ---------------------------------------------------------------------------
// Console (pan / zoom / log / sitrep)
// ---------------------------------------------------------------------------
async function show(player, form) {
  for (let i = 0; i < 10; i++) {
    const r = await form.show(player);
    if (r.cancelationReason !== "UserBusy") return r;
    await system.waitTicks(10);
  }
  return undefined;
}

function sitrep() {
  const lines = [];
  lines.push(`§cLegion bomb: ${S.enemy.progress.toFixed(1)}%§r (+${enemyRatePerDay().toFixed(1)}%/day)`);
  const c = S.compound.centrifuge;
  lines.push(`Centrifuge: ${centrifugeRunning() ? "§arunning" : "§7idle"}§r x${enrichmentSpeed().toFixed(2)}, enriched waiting ${c.enriched}`);
  lines.push(`Radar: ${S.compound.radar?.alive ? "§aonline" : "§cDESTROYED"}§r, compound guns: ${S.compound.turretsAlive}`);
  lines.push(`Soldiers: ${S.soldiers.total}/${CONFIG.soldiers.capPerRealm}`);
  const raids = S.records.filter((r) => r.kind === "raid");
  lines.push(`Raids on the move: ${raids.length} (${raids.filter((r) => inRadar(r)).length} on radar)`);
  lines.push("");
  for (const o of S.outposts) {
    if (!o.discovered) {
      lines.push(`§8${o.name}: unknown`);
      continue;
    }
    const st = o.owner === "allied" ? "§bALLIED" : `§cLegion§r beacons ${o.beaconsLeft}`;
    lines.push(`${o.name} (${o.x}, ${o.z}): ${st}§r refinery ${o.refinery}`);
  }
  if (S.capital?.discovered) lines.push(`§4Capital§r (${S.capital.x}, ${S.capital.z})`);
  else lines.push("§8Capital: location unknown");
  lines.push("");
  const st = S.stats;
  lines.push(`Raids repelled ${st.raidsRepelled}, outposts captured ${st.outpostsCaptured}, planes downed ${st.planesDowned}`);
  return lines.join("\n");
}

async function consoleMenu(player) {
  const f = new ActionFormData()
    .title("War Room")
    .body(`View: ${S.map.cx}, ${S.map.cz}  scale 1:${viewScale()}\n${S.map.zoom ? "Strategic" : "Tactical"} zoom`)
    .button("Situation report")
    .button("Activity log")
    .button(S.map.zoom ? "Zoom in (tactical)" : "Zoom out (strategic)")
    .button("Pan north")
    .button("Pan south")
    .button("Pan west")
    .button("Pan east")
    .button("Center on compound")
    .button("Center on capital");
  const r = await show(player, f);
  if (!r || r.canceled) return;
  const pan = viewScale() * TS / 4;
  switch (r.selection) {
    case 0:
      await show(player, new ActionFormData().title("Situation Report").body(sitrep()).button("Close"));
      return;
    case 1:
      await show(player, new ActionFormData().title("Activity Log")
        .body(S.log.length ? S.log.map((l) => `§7[day ${l.t}]§r ${l.m}`).join("\n") : "Nothing to report.").button("Close"));
      return;
    case 2:
      S.map.zoom = (S.map.zoom + 1) % CONFIG.map.zoomLevels.length;
      break;
    case 3: S.map.cz -= pan; break;
    case 4: S.map.cz += pan; break;
    case 5: S.map.cx -= pan; break;
    case 6: S.map.cx += pan; break;
    case 7:
      S.map.cx = 0;
      S.map.cz = 0;
      break;
    case 8:
      if (S.capital?.discovered) {
        S.map.cx = S.capital.x;
        S.map.cz = S.capital.z;
        S.map.zoom = CONFIG.map.zoomLevels.length - 1;
      } else player.sendMessage("§7The capital's location is still unknown.");
      break;
  }
  S.map.cx = Math.round(S.map.cx);
  S.map.cz = Math.round(S.map.cz);
  markDirty();
  player.playSound("random.click");
}

export function initMapTable() {
  loadCache();
  system.runInterval(guard("survey players", surveyPlayers), CONFIG.map.surveyPerPlayerTicks);
  system.runInterval(guard("radar survey", () => radarSurvey()), CONFIG.radar.survey.intervalTicks);
  system.runInterval(guard("map terrain", terrainTick), 100);
  system.runInterval(guard("map markers", markerTick), CONFIG.map.markerTicks);
  system.runInterval(guard("terrain save", saveCache), 600);
  onInteract("ww2:war_room_console", (p) => consoleMenu(p).catch((e) => console.warn(`[ww2] console: ${e}`)));
}

/** Debug: reveal the whole cached map as land/water noise around known areas. */
export function revealMap() {
  const dim = overworld();
  for (let idx = 0; idx < cache.length; idx++) if (cache[idx] === "0") cache[idx] = "g";
  // sample whatever is loaded for real colours
  for (let idx = 0; idx < cache.length; idx++) sampleCell(dim, idx);
  for (const b of S.capital ? [...S.outposts, S.capital] : S.outposts) b.discovered = true;
  cacheDirty = true;
  shown = new Array(TS * TS).fill("");
  markDirty();
}

export function forceMapRedraw() {
  shown = new Array(TS * TS).fill("");
}
