// Smoke test: load the real add-on scripts against the stub API and run them.
import * as mc from "./stub-server.mjs";
// Builder failures are reported with console.warn; treat them as test failures.
const origWarn = console.warn;
console.warn = (...args) => {
  const m = args.join(" ");
  if (m.includes("could not be applied") || m.includes("build ") && m.includes("failed")) mc.stats.errors.push(m);
  origWarn(...args);
};
const t0 = Date.now();
await import("../../packs/WW2_BP/scripts/main.js");
mc.fireStartup();
const comps = Object.keys(mc.captured.blockComponents);
console.log("block components:", comps.join(", "), "| commands:", mc.captured.commands.map((c) => c.c.name).join(", "));
const p = mc.addPlayer({ x: 5, y: 70, z: 5 });
mc.fireWorldLoad();

const { S } = await import("../../packs/WW2_BP/scripts/core/state.js");
console.log(`layout: ${S.outposts.length} outposts, capital at ${S.capital.x},${S.capital.z} (${Math.round(Math.hypot(S.capital.x, S.capital.z))} blocks)`);
for (const o of S.outposts) {
  const d = Math.hypot(o.x, o.z);
  if (d < 300 || d > 1200) mc.stats.errors.push(`outpost ${o.id} at distance ${d}`);
}
// Build the compound (waits for a player, then runs the builder)
await mc.runTicks(3000);
console.log(`writes into unloaded chunks so far (retried): ${mc.stats.unloadedWrites}`);
console.log(`compound built: ${S.campaign.compoundBuilt}, fills ${mc.stats.fills} (${mc.stats.fillBlocks} blocks, max ${mc.stats.maxFill}), sets ${mc.stats.sets}, ticking areas ${mc.stats.tickingAreas}`);
console.log("spawned:", JSON.stringify(mc.stats.spawns));
// Walk to an outpost and the capital so they get built lazily
const o = S.outposts[0];
p.location = { x: o.x + 10, y: 70, z: o.z + 10 };
await mc.runTicks(1500);
p.location = { x: S.capital.x + 10, y: 70, z: S.capital.z };
await mc.runTicks(2500);
// Every build write must land in a loaded chunk; the old builder silently lost
// hundreds of fill pieces this way (square holes in the bases).
if (mc.stats.unloadedWrites > 0) mc.stats.errors.push(`${mc.stats.unloadedWrites} build writes hit unloaded chunks`);
console.log(`outpost built: ${o.built}/${o.buildComplete} beacons ${o.beaconsLeft}; capital built: ${S.capital.built}/${S.capital.buildComplete} core ${JSON.stringify(S.capital.core)}`);
console.log("spawned:", JSON.stringify(mc.stats.spawns));
// Landing model: gentle approaches land, a firm one is a hard landing, a dive crashes.
{
  const { __test } = await import("../../packs/WW2_BP/scripts/aircraft/planes.js");
  p.location = { x: 600, y: 71, z: 600 };
  const trial = (speed, pitch) => {
    const e = mc.fakeDim.spawnEntity("ww2:fighter", { x: 600, y: 90, z: 600 });
    e.setDynamicProperty("ww2:fuel", 3600);
    const st = { e, speed, yaw: 0, pitch, airborne: true };
    for (let i = 0; i < 600; i++) {
      p.location = { ...e.location }; // the pilot rides along, keeping chunks loaded
      if (!__test.flyStep(st, { throttle: 0, yaw: 0, pitch, pilot: undefined })) return "crash";
      if (!st.airborne) return "landed";
    }
    return "still flying";
  };
  const cases = [[1.0, 8, "landed"], [1.3, 12, "landed"], [1.8, 15, "landed"], [2.2, 45, "crash"], [0.9, 30, "landed"]];
  for (const [speed, pitch, want] of cases) {
    const got = trial(speed, pitch);
    console.log(`landing speed ${speed} pitch ${pitch}: ${got}`);
    if (got !== want) mc.stats.errors.push(`landing speed ${speed} pitch ${pitch}: expected ${want}, got ${got}`);
  }
}
// Back home and run ~2 in-game days of simulation
p.location = { x: 0, y: 70, z: 30 };
const { spawnRaid } = await import("../../packs/WW2_BP/scripts/strategic/sim.js");
const r = spawnRaid("compound", 6);
console.log("debug raid:", r ? `${r.strength} units from ${r.from}` : "none");
await mc.runTicks(48000);
console.log(`after 2 days: enemy ${S.enemy.progress.toFixed(2)}%, records ${S.records.length}, log entries ${S.log.length}, raids repelled ${S.stats.raidsRepelled}`);
for (const l of S.log.slice(0, 8)) console.log("  log:", l.m);
// Debug command path + enemy nuke launch
mc.captured.commands[0].cb({ sourceEntity: p }, "nuke_progress", "100");
await mc.runTicks(40);
console.log(`nuke launched: ${S.enemy.nukeLaunched}, nuke records: ${S.records.filter((x) => x.type === "nuke").length}`);
for (const a of ["status", "reveal", "kit", "tp"]) mc.captured.commands[0].cb({ sourceEntity: p }, a, "1");
await mc.runTicks(20000);
console.log(`end: gameOver=${S.campaign.gameOver}, enemy ${S.enemy.progress.toFixed(1)}%, bytes saved ${(await import("./stub-server.mjs")).world.getDynamicPropertyTotalByteCount()}`);
// Staged nuke at the capital => victory
const { detonateNuke } = await import("../../packs/WW2_BP/scripts/endgame/nuke.js");
S.campaign.gameOver = null;
detonateNuke(mc.fakeDim, { x: S.capital.core.x, y: S.capital.core.y, z: S.capital.core.z }, p);
await mc.runTicks(600);
console.log("spawned total:", JSON.stringify(mc.stats.spawns));
console.log(`after our nuke: gameOver=${S.campaign.gameOver}, capital beacons left ${S.capital.beaconsLeft}, fallout zones ${S.fallout.length}`);
// Atomic bomb far from every player: the blast must load its own chunks and
// clear every column in the radius, all the way up (not just a partial crater).
async function checkBlast(label, detonate, c) {
  const { CONFIG } = await import("../../packs/WW2_BP/scripts/config.js");
  const R = CONFIG.nuke.blastRadius;
  mc.stats.fillLog = [];
  const before = mc.stats.unloadedWrites;
  detonate();
  await mc.runTicks(700);
  const cols = new Map();
  for (const f of mc.stats.fillLog) {
    if (f.from.x !== f.to.x || f.from.z !== f.to.z) continue;
    const k = `${f.from.x},${f.from.z}`;
    const top = Math.max(f.from.y, f.to.y);
    cols.set(k, Math.max(cols.get(k) ?? -999, top));
  }
  let missing = 0, low = 0;
  for (let dx = -R; dx <= R; dx++)
    for (let dz = -R; dz <= R; dz++) {
      if (Math.hypot(dx, dz) > R) continue;
      const top = cols.get(`${c.x + dx},${c.z + dz}`);
      if (top === undefined) missing++;
      else if (top < c.y + 0.7 * CONFIG.nuke.blastHeight - 1) low++;
    }
  console.log(`${label}: ${cols.size} columns cleared, ${missing} missed, ${low} too short, unloaded writes ${mc.stats.unloadedWrites - before}`);
  if (missing || low) mc.stats.errors.push(`${label}: ${missing} columns missed, ${low} not cleared high enough`);
  mc.stats.fillLog = undefined;
}
p.location = { x: 0, y: 71, z: 30 }; // the blast sites below are hundreds of blocks away
{
  const c = { x: 900, y: 70, z: -900 };
  await checkBlast("remote air-dropped nuke", () => detonateNuke(mc.fakeDim, c, p), c);
}
{
  // Placed atomic bomb block triggered by redstone
  const comp = mc.captured.blockComponents["ww2:nuke_block"];
  if (!comp?.onRedstoneUpdate) mc.stats.errors.push("ww2:nuke_block has no redstone handler");
  else {
    const c = { x: -700, y: 70, z: 650 };
    const fake = { typeId: "ww2:nuke_block", dimension: mc.fakeDim, location: { ...c }, setType(t) { this.typeId = t; } };
    await checkBlast("redstone-triggered placed nuke", () => comp.onRedstoneUpdate({ block: fake, dimension: mc.fakeDim, powerLevel: 15, previousPowerLevel: 0 }), { x: c.x, y: c.y, z: c.z });
    if (fake.typeId !== "minecraft:air") mc.stats.errors.push("placed nuke block was not consumed on detonation");
  }
}
console.log(`time ${Date.now() - t0} ms`);
// Guard rails: runaway spawn loops are the classic failure mode of a strategic layer.
const limits = { "ww2:legion": 150, "ww2:fighter": 20, "ww2:bomber": 20, "ww2:map_marker": 64, "ww2:sentry": 40, "ww2:aa_gun": 12 };
for (const [k, max] of Object.entries(limits)) if ((mc.stats.spawns[k] ?? 0) > max) mc.stats.errors.push(`runaway spawns: ${k} = ${mc.stats.spawns[k]} (> ${max})`);
if (!S.campaign.compoundBuilt) mc.stats.errors.push("compound never finished building");
if (!o.buildComplete || !S.capital.buildComplete) mc.stats.errors.push("outpost/capital never finished building");
if (S.campaign.gameOver !== "win") mc.stats.errors.push("nuking the capital core did not win");
if (mc.stats.errors.length) {
  const uniq = [...new Set(mc.stats.errors)];
  console.log(`\n${uniq.length} distinct ERRORS:\n` + uniq.slice(0, 15).join("\n---\n"));
  process.exit(1);
}
console.log("SMOKE OK");
