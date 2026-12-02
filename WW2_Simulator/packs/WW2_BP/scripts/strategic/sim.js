// Strategic layer (§9): raids and enemy aircraft exist as data records that
// move across the map every step, materialize into real entities near
// players, dematerialize when everyone leaves, and auto-resolve fights at
// unattended bases.
import { world, system } from "@minecraft/server";
import { CONFIG, DAY_TICKS } from "../config.js";
import { S, markDirty, nextId, campaignDays } from "../core/state.js";
import { logEvent, titleAll, soundAll, debugLog } from "../core/log.js";
import { guard, dist2D, players, overworld, isLoaded, pick, randRange, nearestPlayerDist, alive } from "../core/util.js";
import { LEGION, spawnLegion } from "../legion/legion.js";
import { centrifugeRunning, setLaunchHook } from "../refinery/nukerace.js";
import { onRadarDestroyed } from "../warroom/radar.js";
import { spawnAIPlane, planeEntityFor } from "../aircraft/planes.js";
import { defeat } from "../endgame/endgame.js";

const STEP = () => CONFIG.strategic.stepTicks;

/** Compound target point: nearest gate. */
function compoundTarget(from) {
  const H = CONFIG.world.compoundSize / 2;
  const north = { x: 0, z: -H - 8 }, south = { x: 0, z: H + 8 };
  return dist2D(from, north) < dist2D(from, south) ? north : south;
}

function legionSources() {
  const src = S.outposts.filter((o) => o.owner === "legion" && o.beaconsLeft > 0);
  if (S.capital && S.capital.beaconsLeft > 0) src.push(S.capital);
  return src;
}

function onlineOverworld() {
  return players().filter((p) => p.dimension.id === "minecraft:overworld");
}

// ---------------------------------------------------------------------------
// Spawning records
// ---------------------------------------------------------------------------
export function spawnRaid(targetId = "compound", size) {
  const sources = legionSources();
  if (!sources.length || S.records.length >= CONFIG.strategic.maxRecords) return undefined;
  const R = CONFIG.raids;
  const days = campaignDays();
  let n = size ?? (R.baseSize + R.sizePerOnlinePlayer * Math.max(1, onlineOverworld().length)) * (1 + R.escalationPerDay * days);
  if (centrifugeRunning()) n *= R.centrifugeMultiplier;
  n = Math.max(2, Math.min(R.maxSize, Math.round(n)));
  let target;
  if (targetId === "compound") target = null;
  else target = S.outposts.find((o) => o.id === targetId);
  const src = target ? sources.reduce((a, b) => (dist2D(a, target) < dist2D(b, target) ? a : b)) : pick(sources);
  const tp = target ? { x: target.x, z: target.z } : compoundTarget(src);
  const rec = {
    id: nextId(), kind: "raid", faction: "legion", x: src.x, z: src.z, tx: tp.x, tz: tp.z, target: targetId,
    strength: n, start: n, materialized: false, entityIds: [], from: src.id,
  };
  S.records.push(rec);
  markDirty();
  if (inRadar(rec)) logEvent(`Radar: Legion raiding party (${n}) moving out from ${src.name}.`, true);
  debugLog(`raid ${rec.id} n=${n} from ${src.id} -> ${targetId}`);
  return rec;
}

export function spawnEnemyPlane(mission) {
  const sources = S.outposts.filter((o) => o.owner === "legion");
  if (S.capital) sources.push(S.capital);
  if (!sources.length || S.records.length >= CONFIG.strategic.maxRecords) return undefined;
  const src = pick(sources);
  const rec = {
    id: nextId(), kind: "plane", type: mission === "bomb" ? "bomber" : "fighter", mission, faction: "legion",
    x: src.x, z: src.z, y: 140, tx: 0, tz: 0, hp: CONFIG.aircraft.health[mission === "bomb" ? "bomber" : "fighter"],
    materialized: false, entityId: null, home: src.id, phase: "out", bombs: mission === "bomb" ? 4 : 0,
  };
  if (mission === "patrol") {
    const a = Math.random() * Math.PI * 2;
    rec.tx = Math.round(Math.cos(a) * randRange(150, 500));
    rec.tz = Math.round(Math.sin(a) * randRange(150, 500));
  }
  S.records.push(rec);
  markDirty();
  if (inRadar(rec)) logEvent(`Radar: enemy ${rec.type} airborne from ${src.name}.`, true);
  return rec;
}

function launchEnemyNuke() {
  if (!S.capital) return;
  const rec = {
    id: nextId(), kind: "plane", type: "nuke", mission: "nuke", faction: "legion", x: S.capital.x, z: S.capital.z, y: 150,
    tx: 0, tz: 0, hp: CONFIG.nuke.nukeBomberHealth, materialized: false, entityId: null, home: "capital", phase: "out", bombs: 1,
  };
  S.records.push(rec);
  for (let i = 0; i < CONFIG.nuke.escortCount; i++) {
    const e = spawnEnemyPlane("escort");
    if (e) {
      e.x = rec.x + (i ? 20 : -20);
      e.z = rec.z;
      e.escortOf = rec.id;
    }
  }
  markDirty();
  titleAll("§4☢ ENEMY NUKE LAUNCHED", "§cShoot down the bomber before it reaches the compound!");
  soundAll("mob.wither.spawn", 0.7);
  logEvent("THE LEGION NUKE BOMBER HAS LAUNCHED. Man the AA guns and scramble the fighter!", true);
}

// ---------------------------------------------------------------------------
// Radar helper (also used by the map)
// ---------------------------------------------------------------------------
export function radarSites() {
  const list = [];
  if (S.compound.radar?.alive && S.compound.radar.pos) list.push({ x: S.compound.radar.pos.x, z: S.compound.radar.pos.z });
  for (const o of S.outposts) if (o.owner === "allied" && o.radarAlive && o.radar) list.push({ x: o.radar.x, z: o.radar.z });
  return list;
}
export function inRadar(p) {
  const r = CONFIG.radar.radius;
  return radarSites().some((s) => dist2D(s, p) <= r);
}

// ---------------------------------------------------------------------------
// Materialization
// ---------------------------------------------------------------------------
function liveRaidEntities() {
  let n = 0;
  for (const r of S.records) if (r.kind === "raid" && r.materialized) n += r.entityIds.length;
  return n;
}

function materializeRaid(rec) {
  const dim = overworld();
  const center = { x: rec.x, y: 64, z: rec.z };
  if (!isLoaded(dim, center)) return;
  const room = CONFIG.strategic.maxLiveRaidEntities - liveRaidEntities();
  if (room <= 0) return;
  const top = dim.getTopmostBlock({ x: Math.floor(rec.x), z: Math.floor(rec.z) });
  if (!top) return;
  rec.entityIds = [];
  const count = Math.min(rec.strength, room);
  for (let i = 0; i < count; i++) {
    const x = rec.x + randRange(-4, 4), z = rec.z + randRange(-4, 4);
    let y = top.location.y + 1;
    try {
      const t = dim.getTopmostBlock({ x: Math.floor(x), z: Math.floor(z) });
      if (t) y = t.location.y + 1;
    } catch {}
    const role = Math.random() < CONFIG.raids.officerChance ? "officer" : "rifleman";
    const e = spawnLegion(dim, { x, y, z }, role, { raid: rec.id });
    if (e) rec.entityIds.push(e.id);
  }
  rec.materialized = rec.entityIds.length > 0;
  markDirty();
  debugLog(`raid ${rec.id} materialized (${rec.entityIds.length})`);
}

function dematerializeRaid(rec) {
  for (const id of rec.entityIds) {
    const e = world.getEntity(id);
    try {
      if (e) e.remove();
    } catch {}
  }
  rec.entityIds = [];
  rec.materialized = false;
  markDirty();
  debugLog(`raid ${rec.id} dematerialized (strength ${rec.strength})`);
}

/** Move loaded raid units toward their objective while nobody is watching. */
function marchUnits(rec, ents) {
  const dim = overworld();
  for (const e of ents) {
    if (dim.getPlayers({ location: e.location, maxDistance: 24 }).length) continue;
    const dx = rec.tx - e.location.x, dz = rec.tz - e.location.z;
    const d = Math.hypot(dx, dz);
    if (d < 20) continue;
    const step = Math.min(CONFIG.raids.speedBlocksPerStep, d);
    const nx = e.location.x + (dx / d) * step, nz = e.location.z + (dz / d) * step;
    if (!isLoaded(dim, { x: nx, y: e.location.y, z: nz })) continue;
    try {
      const t = dim.getTopmostBlock({ x: Math.floor(nx), z: Math.floor(nz) });
      if (t && !t.isLiquid) e.teleport({ x: nx, y: t.location.y + 1, z: nz }, { facingLocation: { x: rec.tx, y: t.location.y + 1, z: rec.tz } });
    } catch {}
  }
}

/**
 * A fight is "watched" if players are near the raid, or near its objective
 * while the raid closes in. Watched raids are real mobs; unwatched raids that
 * reach their objective are auto-resolved. `slack` adds hysteresis so a raid
 * doesn't flip between the two states every step.
 */
function isWatched(rec, slack = 0) {
  const d = dist2D(rec, { x: rec.tx, z: rec.tz });
  const matDist = slack ? CONFIG.strategic.dematerializeDistance : CONFIG.strategic.materializeDistance;
  return nearestPlayerDist(rec) < matDist || (d < 200 + slack && nearestPlayerDist({ x: rec.tx, z: rec.tz }) < 160 + slack);
}

function stepRaid(rec) {
  if (rec.materialized) {
    const ents = rec.entityIds.map((id) => world.getEntity(id)).filter((e) => alive(e));
    if (!ents.length) {
      if (rec.strength <= 0) return "dead";
      rec.materialized = false; // units unloaded: continue abstractly
      rec.entityIds = [];
    } else {
      rec.x = ents.reduce((s, e) => s + e.location.x, 0) / ents.length;
      rec.z = ents.reduce((s, e) => s + e.location.z, 0) / ents.length;
      if (!isWatched(rec, 32)) dematerializeRaid(rec);
      else {
        marchUnits(rec, ents);
        sabotageRadar(rec, ents);
      }
      return "ok";
    }
  }
  const d = dist2D(rec, { x: rec.tx, z: rec.tz });
  const watched = isWatched(rec);
  if (watched) {
    materializeRaid(rec);
    if (rec.materialized) return "ok";
  }
  if (d <= 24) return watched ? "ok" : autoResolve(rec);
  const step = Math.min(CONFIG.raids.speedBlocksPerStep, d);
  rec.x += ((rec.tx - rec.x) / d) * step;
  rec.z += ((rec.tz - rec.z) / d) * step;
  return "ok";
}

/** Raiders that reach the compound radar sabotage it. */
function sabotageRadar(rec, ents) {
  const r = S.compound.radar;
  if (!r?.alive || !r.pos) return;
  for (const e of ents) {
    if (Math.hypot(e.location.x - r.pos.x, e.location.z - r.pos.z) < 6) {
      const dim = overworld();
      try {
        dim.getBlock(r.pos)?.setType("minecraft:air");
        dim.createExplosion(r.pos, 2, { breaksBlocks: false });
      } catch {}
      onRadarDestroyed("compound");
      return;
    }
  }
}

// ---------------------------------------------------------------------------
// Auto-resolve
// ---------------------------------------------------------------------------
function autoResolve(rec) {
  let D, label;
  const targetOutpost = rec.target === "compound" ? null : S.outposts.find((o) => o.id === rec.target);
  if (!targetOutpost) {
    D = 4 + 3 * S.compound.turretsAlive + Math.min(S.soldiers.total, 12);
    label = "the compound";
  } else {
    if (targetOutpost.owner !== "allied") return "dead"; // already Legion again
    D = 3 + Math.min(S.soldiers.total, 6);
    label = targetOutpost.name;
  }
  let R = rec.strength, turretLosses = 0;
  for (let round = 0; round < 6 && R > 0; round++) {
    R -= Math.ceil(D / 5 * randRange(0.6, 1.4));
    if (Math.random() < R / (R + D)) {
      if (!targetOutpost && S.compound.turretsAlive > 0) {
        S.compound.turretsAlive--;
        S.compound.pendingTurretDamage = (S.compound.pendingTurretDamage ?? 0) + 1;
        turretLosses++;
      }
      D = Math.max(1, D - 3);
    }
  }
  if (R <= 0) {
    S.stats.raidsRepelled++;
    logEvent(`A raid of ${rec.start} hit ${label} and was repelled${turretLosses ? ` (${turretLosses} gun${turretLosses > 1 ? "s" : ""} lost)` : ""}.`, true);
  } else if (!targetOutpost) {
    let msg = `Raiders broke through at the compound (${R} survivors)`;
    if (S.compound.radar?.alive) {
      onRadarDestroyed("compound", true);
      msg += " and blew up the radar tower";
    }
    logEvent(`${msg}. Rebuild and reinforce!`, true);
  } else {
    targetOutpost.owner = "legion";
    if (targetOutpost.refinery === "captured") targetOutpost.refinery = "active";
    logEvent(`${targetOutpost.name} was RETAKEN by the Legion!`, true);
  }
  markDirty();
  return "dead";
}

function applyPendingTurretDamage() {
  const n = S.compound.pendingTurretDamage ?? 0;
  if (n <= 0) return;
  const dim = overworld();
  if (nearestPlayerDist({ x: 0, z: 0 }) > 120) return;
  const turrets = dim.getEntities({ families: ["ww2_turret"], location: { x: 0, y: S.campaign.groundY, z: 0 }, maxDistance: 160 })
    .filter((t) => t.getDynamicProperty("ww2:base") === "compound");
  let done = 0;
  for (const t of turrets) {
    if (done >= n) break;
    try {
      // removed rather than killed: turretsAlive was already decremented
      t.dimension.spawnParticle("minecraft:huge_explosion_emitter", t.location);
      t.remove();
      done++;
    } catch {}
  }
  S.compound.pendingTurretDamage = 0;
  markDirty();
}

// ---------------------------------------------------------------------------
// Enemy aircraft records
// ---------------------------------------------------------------------------
function planeTarget(rec) {
  if (rec.mission === "escort") {
    const lead = S.records.find((r) => r.id === rec.escortOf);
    if (lead) return { x: lead.x + 15, z: lead.z };
    return { x: 0, z: 0 };
  }
  if (rec.phase === "back") {
    const home = rec.home === "capital" ? S.capital : S.outposts.find((o) => o.id === rec.home);
    return home ? { x: home.x, z: home.z } : { x: rec.x, z: rec.z };
  }
  if (rec.mission === "patrol") return { x: rec.tx, z: rec.tz };
  return { x: 0, z: 0 }; // bomb / nuke: the compound
}

function stepPlane(rec) {
  const ent = rec.materialized ? planeEntityFor(rec) : undefined;
  if (rec.materialized && !ent) {
    rec.materialized = false; // unloaded or gone
    rec.entityId = null;
  }
  const t = planeTarget(rec);
  if (ent) {
    rec.x = ent.location.x;
    rec.z = ent.location.z;
    rec.y = ent.location.y;
    if (nearestPlayerDist(rec) > CONFIG.strategic.dematerializeDistance * 2) {
      try {
        ent.remove();
      } catch {}
      rec.materialized = false;
      rec.entityId = null;
    }
  } else {
    const speed = rec.type === "nuke" ? CONFIG.nuke.nukeBomberSpeedPerStep : CONFIG.aircraft.enemyPlaneSpeedPerStep;
    const d = dist2D(rec, t);
    if (d > 1) {
      const s = Math.min(speed, d);
      rec.x += ((t.x - rec.x) / d) * s;
      rec.z += ((t.z - rec.z) / d) * s;
      rec.heading = Math.atan2(-(t.x - rec.x), t.z - rec.z) * 180 / Math.PI;
    }
    if (nearestPlayerDist(rec) < CONFIG.strategic.materializeDistance * 1.5 && isLoaded(overworld(), { x: rec.x, y: 100, z: rec.z })) {
      rec.spawns = (rec.spawns ?? 0) + 1;
      if (rec.spawns > 12) return "dead"; // safety valve: never respawn a plane endlessly
      const e = spawnAIPlane(rec);
      if (e) {
        rec.materialized = true;
        rec.entityId = e.id;
      }
    }
  }
  const dT = dist2D(rec, t);
  if (dT < 40) {
    if (rec.phase === "back") return "dead"; // landed home
    if (rec.mission === "patrol" || rec.mission === "escort") {
      if (rec.mission === "patrol") rec.phase = "back";
      return "ok";
    }
    if (!rec.materialized) return resolveAirStrike(rec);
  }
  return "ok";
}

/** Bomber reached an unattended compound. AA guns get a chance first. */
function resolveAirStrike(rec) {
  const aa = Math.max(0, S.compound.info?.aa?.length ?? 1) * (S.compound.turretsAlive > 0 ? 1 : 0);
  const pShoot = rec.type === "nuke" ? 1 - Math.pow(0.55, aa + Math.min(2, S.soldiers.total / 6)) : 1 - Math.pow(0.6, aa);
  if (Math.random() < pShoot) {
    onEnemyPlaneDowned(rec, "compound AA");
    return "dead";
  }
  if (rec.type === "nuke") {
    defeat("The Legion nuke bomber reached the compound.");
    return "dead";
  }
  // conventional bombing
  if (S.compound.turretsAlive > 0 && Math.random() < 0.6) {
    S.compound.turretsAlive--;
    S.compound.pendingTurretDamage = (S.compound.pendingTurretDamage ?? 0) + 1;
    logEvent("Enemy bombers hit the compound: a gun emplacement was destroyed.", true);
  } else if (S.compound.radar?.alive && Math.random() < 0.5) {
    onRadarDestroyed("compound", true);
  } else logEvent("Enemy bombers struck the compound but missed their targets.", true);
  rec.phase = "back";
  markDirty();
  return "ok";
}

export function onEnemyPlaneDowned(rec, by) {
  S.stats.planesDowned++;
  if (rec.type === "nuke") {
    S.enemy.progress = CONFIG.enemyNuke.afterShotDown;
    S.enemy.milestones = S.enemy.milestones.filter((m) => m <= S.enemy.progress);
    S.enemy.nukeLaunched = false;
    titleAll("§aNUKE BOMBER DOWN!", `§7Legion bomb program set back to ${CONFIG.enemyNuke.afterShotDown}%`);
    soundAll("random.levelup", 0.6);
    logEvent(`The Legion nuke bomber was SHOT DOWN by ${by}! Their program falls back to ${CONFIG.enemyNuke.afterShotDown}%.`, true);
  } else if (by === "a crash") {
    logEvent(`An enemy ${rec.type} crashed.`);
  } else {
    logEvent(`Enemy ${rec.type} shot down by ${by}.`, true);
  }
  S.records = S.records.filter((r) => r.id !== rec.id);
  markDirty();
}

// ---------------------------------------------------------------------------
// Scheduling
// ---------------------------------------------------------------------------
function schedule() {
  const days = campaignDays();
  const esc = 1 + CONFIG.raids.escalationPerDay * days;
  const frac = STEP() / DAY_TICKS;
  const T = S.timers;
  T.raidDebt += CONFIG.raids.baseRaidsPerDay * esc * (centrifugeRunning() ? CONFIG.raids.centrifugeMultiplier : 1) * frac;
  T.patrolDebt += CONFIG.aircraft.enemyPatrolsPerDay * frac;
  T.bombingDebt += CONFIG.aircraft.enemyBombingRunsPerDay * Math.min(2, esc) * frac;
  T.counterDebt = (T.counterDebt ?? 0) + CONFIG.raids.counterattackChancePerDay * frac * S.outposts.filter((o) => o.owner === "allied").length;
  if (T.raidDebt >= 1) {
    T.raidDebt -= 1;
    spawnRaid("compound");
  }
  if (T.patrolDebt >= 1) {
    T.patrolDebt -= 1;
    spawnEnemyPlane("patrol");
  }
  if (T.bombingDebt >= 1) {
    T.bombingDebt -= 1;
    spawnEnemyPlane("bomb");
  }
  if (T.counterDebt >= 1) {
    T.counterDebt -= 1;
    const mine = S.outposts.filter((o) => o.owner === "allied");
    if (mine.length) spawnRaid(pick(mine).id);
  }
}

function simStep() {
  if (!S.campaign.compoundBuilt || S.campaign.gameOver) return;
  if (onlineOverworld().length === 0) return; // world paused for players anyway
  schedule();
  const keep = [];
  for (const rec of S.records) {
    let r = "ok";
    try {
      r = rec.kind === "raid" ? stepRaid(rec) : stepPlane(rec);
    } catch (e) {
      console.warn(`[ww2] record ${rec.id}: ${e}`);
    }
    if (r !== "dead") keep.push(rec);
  }
  S.records = keep;
  applyPendingTurretDamage();
  markDirty();
}

export function initStrategic() {
  setLaunchHook(launchEnemyNuke);
  system.runInterval(guard("strategic step", simStep), STEP());

  // Raid unit deaths reduce record strength.
  world.afterEvents.entityDie.subscribe(
    guard("raid unit die", (ev) => {
      let rid;
      try {
        rid = ev.deadEntity.getDynamicProperty("ww2:raid");
      } catch {}
      if (typeof rid !== "number") return;
      const rec = S.records.find((r) => r.id === rid);
      if (!rec) return;
      rec.strength = Math.max(0, rec.strength - 1);
      rec.entityIds = rec.entityIds.filter((id) => id !== ev.deadEntity.id);
      if (rec.strength <= 0) {
        S.stats.raidsRepelled++;
        S.records = S.records.filter((r) => r !== rec);
        logEvent(`Raiding party of ${rec.start} wiped out!`, true);
      }
      markDirty();
    }),
    { entityTypes: [LEGION] }
  );

  // Stale raid units that load back in after their record moved on are removed.
  world.afterEvents.entityLoad.subscribe(
    guard("raid unit load", (ev) => {
      const e = ev.entity;
      if (e.typeId !== LEGION) return;
      const rid = e.getDynamicProperty("ww2:raid");
      if (typeof rid !== "number") return;
      const rec = S.records.find((r) => r.id === rid);
      if (!rec || !rec.materialized || !rec.entityIds.includes(e.id)) e.remove();
    })
  );
  // Same for AI planes whose record is gone.
  world.afterEvents.entityLoad.subscribe(
    guard("ai plane load", (ev) => {
      const e = ev.entity;
      if (!e.typeId.startsWith("ww2:") || !["ww2:fighter", "ww2:bomber", "ww2:nuke_bomber"].includes(e.typeId)) return;
      const rid = e.getDynamicProperty("ww2:record");
      if (typeof rid !== "number") return;
      const rec = S.records.find((r) => r.id === rid);
      if (!rec || rec.entityId !== e.id) e.remove();
    })
  );
}

