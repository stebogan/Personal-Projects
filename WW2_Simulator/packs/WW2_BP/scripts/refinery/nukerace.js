// The nuke race (§8): allied refinery machines, enemy bomb progress, refinery
// sabotage and outpost capture / forward bases.
import { world, system, BlockPermutation } from "@minecraft/server";
import { ActionFormData } from "@minecraft/server-ui";
import { CONFIG, DAY_TICKS } from "../config.js";
import { S, markDirty } from "../core/state.js";
import { logEvent, titleAll, soundAll } from "../core/log.js";
import { guard, countItem, takeItem, giveItem, players, dist, overworld, isLoaded } from "../core/util.js";
import { hudLine } from "../core/hud.js";
import { onInteract } from "../core/interact.js";
import { LEGION } from "../legion/legion.js";

const STEP = 20;

// ---------------------------------------------------------------------------
// Enemy progress
// ---------------------------------------------------------------------------
export function enemyRatePerDay() {
  let r = 0;
  for (const o of S.outposts) if (o.owner === "legion" && o.refinery === "active") r += CONFIG.enemyNuke.perRefineryPerDay;
  if (S.capital && S.capital.refinery === "active") r += CONFIG.enemyNuke.capitalPerDay;
  return r;
}

/** Hook set by the strategic layer to launch the enemy nuke bomber. */
let launchHook = () => {};
export function setLaunchHook(fn) {
  launchHook = fn;
}

export function addEnemyProgress(delta) {
  const before = S.enemy.progress;
  S.enemy.progress = Math.max(0, Math.min(100, S.enemy.progress + delta));
  for (const m of CONFIG.enemyNuke.milestones) {
    if (before < m && S.enemy.progress >= m && !S.enemy.milestones.includes(m)) {
      S.enemy.milestones.push(m);
      titleAll(`§c☢ ${m}%`, `§7${CONFIG.faction.enemyName} bomb program`);
      soundAll("mob.wither.ambient", 0.6);
      logEvent(`Intelligence: the Legion bomb is ${m}% complete!`, true);
    }
  }
  if (S.enemy.progress < before) S.enemy.milestones = S.enemy.milestones.filter((m) => m <= S.enemy.progress);
  if (S.enemy.progress >= 100 && !S.enemy.nukeLaunched && !S.campaign.gameOver) {
    S.enemy.nukeLaunched = true;
    launchHook();
  }
  markDirty();
}

function progressTick() {
  if (S.campaign.gameOver || !S.campaign.compoundBuilt) return;
  addEnemyProgress((enemyRatePerDay() * STEP) / DAY_TICKS);
}

export function onRefineryDestroyed(base, source) {
  if (base.refinery !== "active" && base.refinery !== "captured") return;
  const wasEnemy = base.refinery === "active";
  base.refinery = "destroyed";
  S.stats.refineriesDestroyed++;
  if (wasEnemy) addEnemyProgress(-CONFIG.enemyNuke.destroyPenalty);
  markDirty();
  const who = source?.typeId === "minecraft:player" ? /** @type {any} */ (source).name : "Allied forces";
  logEvent(`${who} destroyed the refinery at ${base.name}! Enemy bomb -${CONFIG.enemyNuke.destroyPenalty}%.`, true);
}

// ---------------------------------------------------------------------------
// Allied refinery machines (state-based so they run while unloaded)
// ---------------------------------------------------------------------------
const ticksPerUnit = () => (CONFIG.refinery.centrifugeDaysPerCore * DAY_TICKS) / CONFIG.refinery.coreEnrichedNeeded;
export function enrichmentSpeed() {
  const captured = S.outposts.filter((o) => o.refinery === "captured").length;
  return 1 + captured * CONFIG.refinery.capturedRefineryBoost;
}
export function centrifugeRunning() {
  const c = S.compound.centrifuge;
  return c.dust >= 1 && c.fuel >= CONFIG.refinery.centrifugeFuelPerUnit;
}

function machineTick() {
  if (S.campaign.gameOver) return;
  const c = S.compound.centrifuge;
  const running = centrifugeRunning();
  if (running !== c.running) {
    c.running = running;
    if (running) logEvent("The centrifuge is spinning. The Legion will hear it - expect heavier raids.", true);
    markDirty();
  }
  if (running) {
    c.progress += (STEP / ticksPerUnit()) * enrichmentSpeed();
    while (c.progress >= 1 && centrifugeRunning()) {
      c.progress -= 1;
      c.dust -= 1;
      c.fuel -= CONFIG.refinery.centrifugeFuelPerUnit;
      c.enriched += 1;
      logEvent(`Centrifuge produced 1 Enriched Uranium (${c.enriched} waiting).`);
    }
    markDirty();
  }
  const st = S.compound.still;
  if (st.coal > 0) {
    st.progress += STEP / CONFIG.refinery.stillTicks;
    while (st.progress >= 1 && st.coal > 0) {
      st.progress -= 1;
      st.coal--;
      st.fuel++;
    }
    markDirty();
  }
}

function fmtEta(units) {
  const ticks = (units * ticksPerUnit()) / enrichmentSpeed();
  return `${(ticks / DAY_TICKS).toFixed(2)} days`;
}

async function showForm(player, form) {
  for (let i = 0; i < 10; i++) {
    const r = await form.show(player);
    if (r.cancelationReason !== "UserBusy") return r;
    await system.waitTicks(10);
  }
  return undefined;
}

async function centrifugeMenu(player) {
  const c = S.compound.centrifuge;
  const f = new ActionFormData()
    .title("Centrifuge")
    .body(
      `Status: ${centrifugeRunning() ? "§aRUNNING§r" : "§7idle§r"}  speed x${enrichmentSpeed().toFixed(2)}\n` +
        `Uranium dust: ${c.dust}\nFuel (coal): ${c.fuel}  (${CONFIG.refinery.centrifugeFuelPerUnit} per unit)\n` +
        `Current unit: ${(c.progress * 100).toFixed(0)}%  ETA ${fmtEta(1 - c.progress)}\nEnriched ready: §a${c.enriched}§r\n\n` +
        `A bomb core needs ${CONFIG.refinery.coreEnrichedNeeded} enriched uranium.`
    )
    .button(`Load uranium dust (${countItem(player, "ww2:uranium_dust")})`)
    .button(`Load coal/charcoal (${countItem(player, "minecraft:coal") + countItem(player, "minecraft:charcoal")})`)
    .button(`Collect enriched uranium (${c.enriched})`);
  const r = await showForm(player, f);
  if (!r || r.canceled) return;
  if (r.selection === 0) c.dust += takeItem(player, "ww2:uranium_dust", 999);
  if (r.selection === 1) c.fuel += takeItem(player, "minecraft:coal", 999) + takeItem(player, "minecraft:charcoal", 999);
  if (r.selection === 2 && c.enriched > 0) {
    giveItem(player, "ww2:enriched_uranium", c.enriched);
    c.enriched = 0;
  }
  markDirty();
  player.playSound("random.click");
}

async function stillMenu(player) {
  const st = S.compound.still;
  const f = new ActionFormData()
    .title("Fuel Still")
    .body(`Coal queued: ${st.coal}\nPlane Fuel ready: §6${st.fuel}§r\n1 coal/charcoal -> 1 Plane Fuel`)
    .button("Load coal/charcoal")
    .button(`Collect fuel (${st.fuel})`);
  const r = await showForm(player, f);
  if (!r || r.canceled) return;
  if (r.selection === 0) st.coal += takeItem(player, "minecraft:coal", 999) + takeItem(player, "minecraft:charcoal", 999);
  if (r.selection === 1 && st.fuel > 0) {
    giveItem(player, "ww2:plane_fuel", st.fuel);
    st.fuel = 0;
  }
  markDirty();
}

function crusher(player, block) {
  const n = Math.min(16, countItem(player, "ww2:raw_uranium"));
  if (n <= 0) {
    hudLine(player, "machine", "§7Crusher: bring Raw Uranium (mined from uranium ore).", 60);
    return;
  }
  takeItem(player, "ww2:raw_uranium", n);
  const dim = block.dimension;
  const loc = block.center();
  dim.playSound("block.grindstone.use", loc);
  hudLine(player, "machine", `§eCrushing ${n} raw uranium...`, CONFIG.refinery.crusherTicks);
  system.runTimeout(() => {
    try {
      giveItem(player, "ww2:uranium_dust", n);
      dim.spawnParticle("minecraft:falling_dust_gravel_particle", loc);
      player.playSound("random.pop");
    } catch {}
  }, CONFIG.refinery.crusherTicks);
}

function bombBay(player, block) {
  if (countItem(player, "ww2:bomb_core") < 1 || countItem(player, "ww2:bomb_casing") < 1) {
    hudLine(player, "machine", "§7Bomb Bay: bring a Bomb Core and a Bomb Casing to assemble the bomb.", 80);
    return;
  }
  takeItem(player, "ww2:bomb_core", 1);
  takeItem(player, "ww2:bomb_casing", 1);
  const dim = block.dimension;
  const loc = block.center();
  dim.playSound("beacon.activate", loc);
  hudLine(player, "machine", "§6Assembling the atomic bomb...", 100);
  system.runTimeout(() => {
    giveItem(player, "ww2:nuke", 1);
    dim.playSound("random.anvil_use", loc);
    logEvent(`${player.name} assembled the ATOMIC BOMB. Load it onto the bomber.`, true);
    titleAll("§eBomb assembled", "§7Load it onto the bomber and fly to the Legion capital");
  }, 100);
}

// ---------------------------------------------------------------------------
// Capture (§8.4)
// ---------------------------------------------------------------------------
function captureTick() {
  const dim = overworld();
  for (const o of S.outposts) {
    if (o.owner !== "legion" || !o.built || o.beaconsLeft > 0 || !o.flag) continue;
    const near = players().filter((p) => dist(p.location, o.flag) <= CONFIG.capture.flagRadius);
    if (!near.length || !isLoaded(dim, o.flag)) {
      if (o.capture > 0) {
        o.capture = Math.max(0, o.capture - 2);
        markDirty();
      }
      continue;
    }
    const enemies = dim.getEntities({ type: LEGION, location: o.flag, maxDistance: CONFIG.capture.radius }).length;
    if (enemies > 0) {
      for (const p of near) hudLine(p, "capture", `§cCapture blocked: ${enemies} Legion soldiers remain nearby`, 30);
      continue;
    }
    o.capture += 1;
    markDirty();
    const pct = Math.min(100, (o.capture / CONFIG.capture.holdSeconds) * 100);
    for (const p of near) hudLine(p, "capture", `§bCapturing ${o.name}: ${pct.toFixed(0)}%`, 30);
    if (o.capture >= CONFIG.capture.holdSeconds) captureOutpost(o, near);
  }
}

export function captureOutpost(o, by = []) {
  o.owner = "allied";
  o.capture = 0;
  if (o.refinery === "active") o.refinery = "captured";
  S.stats.outpostsCaptured++;
  markDirty();
  const dim = overworld();
  try {
    if (o.flag && isLoaded(dim, o.flag)) dim.setBlockPermutation(o.flag, BlockPermutation.resolve("ww2:capture_flag", { "ww2:captured": true }));
  } catch {}
  // Turn the outpost's guns and planes to our side.
  try {
    for (const e of dim.getEntities({ location: { x: o.x, y: o.y ?? 64, z: o.z }, maxDistance: CONFIG.world.outpostSize })) {
      if (e.getDynamicProperty("ww2:base") !== o.id) continue;
      e.triggerEvent("ww2:set_allied");
      e.setDynamicProperty("ww2:faction", "allied");
      try {
        e.setProperty("ww2:faction", 0);
      } catch {}
    }
  } catch {}
  logEvent(`${o.name} CAPTURED${by.length ? ` by ${by.map((p) => p.name).join(", ")}` : ""}! Forward base established.`, true);
  titleAll("§bOutpost captured", `§7${o.name} is now an Allied forward base`);
  soundAll("random.levelup", 0.8);
}

function flagInteract(player, block) {
  const o = S.outposts.find((x) => x.flag && dist(x.flag, block.location) < 1);
  if (!o) return;
  if (o.owner === "allied") {
    player.setSpawnPoint({ ...block.location, y: block.location.y + 1, dimension: block.dimension });
    hudLine(player, "flag", `§aRespawn point set at forward base ${o.name}.`, 80);
  } else if (o.beaconsLeft > 0) {
    hudLine(player, "flag", `§cDestroy the ${o.beaconsLeft} spawn beacon(s) first, then hold the flag for ${CONFIG.capture.holdSeconds}s.`, 80);
  } else {
    hudLine(player, "flag", `§eClear the area of Legion soldiers and stay near the flag for ${CONFIG.capture.holdSeconds}s.`, 80);
  }
}

export function initNukeRace() {
  system.runInterval(guard("enemy progress", progressTick), STEP);
  system.runInterval(guard("machines", machineTick), STEP);
  system.runInterval(guard("capture", captureTick), 20);
  onInteract("ww2:crusher", crusher);
  onInteract("ww2:centrifuge", (p) => centrifugeMenu(p).catch((e) => console.warn(e)));
  onInteract("ww2:fuel_still", (p) => stillMenu(p).catch((e) => console.warn(e)));
  onInteract("ww2:bomb_bay", bombBay);
  onInteract("ww2:capture_flag", flagInteract);
  onInteract("ww2:refinery_core", (p) =>
    hudLine(p, "machine", "§cLegion refinery: destroy it with satchel charges or bombs, or capture the outpost.", 80)
  );
  onInteract("ww2:nuke_facility", (p) =>
    hudLine(p, "machine", "§4The Legion nuke facility. Only an atomic bomb can destroy it.", 80)
  );

  // Uranium ore: needs an iron pickaxe or better to drop Raw Uranium.
  const OK = new Set(["minecraft:iron_pickaxe", "minecraft:diamond_pickaxe", "minecraft:netherite_pickaxe"]);
  world.afterEvents.playerBreakBlock.subscribe(
    guard("uranium ore", (ev) => {
      const id = ev.brokenBlockPermutation.type.id;
      if (id !== "ww2:uranium_ore" && id !== "ww2:deepslate_uranium_ore") return;
      const tool = ev.itemStackBeforeBreak?.typeId;
      if (!tool || !OK.has(tool)) {
        hudLine(ev.player, "ore", "§7Uranium needs an iron pickaxe or better.", 60);
        return;
      }
      giveItem(ev.player, "ww2:raw_uranium", 1);
      ev.player.addExperience(3);
    })
  );
}

