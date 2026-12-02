// Win / lose / stats / campaign reset (§13.2-13.4).
import { world, BlockPermutation } from "@minecraft/server";
import { CONFIG } from "../config.js";
import { S, markDirty, saveState, campaignDays } from "../core/state.js";
import { logEvent, titleAll, soundAll } from "../core/log.js";
import { withLoaded } from "../world/builder.js";

export function statsText() {
  const st = S.stats;
  return [
    `Days survived: ${campaignDays().toFixed(1)}`,
    `Raids repelled: ${st.raidsRepelled}`,
    `Outposts captured: ${st.outpostsCaptured}`,
    `Enemy refineries destroyed: ${st.refineriesDestroyed}`,
    `Planes downed: ${st.planesDowned}`,
    `Soldiers lost: ${st.soldiersLost}`,
  ].join("\n");
}

export function victory(reason) {
  if (S.campaign.gameOver) return;
  S.campaign.gameOver = "win";
  markDirty();
  saveState(true);
  titleAll("§a§lVICTORY", `§7${reason}`);
  soundAll("random.toast");
  logEvent(`VICTORY: ${reason}`, true);
  world.sendMessage(`§a=== VICTORY ===§r\n${statsText()}\n§7An operator can start a new campaign with /ww2:debug reset_campaign`);
}

export function defeat(reason) {
  if (S.campaign.gameOver) return;
  S.campaign.gameOver = "lose";
  markDirty();
  saveState(true);
  titleAll("§4§lDEFEAT", `§7${reason}`);
  soundAll("mob.wither.death", 0.5);
  logEvent(`DEFEAT: ${reason}`, true);
  world.sendMessage(`§4=== DEFEAT ===§r\n${statsText()}\n§7An operator can start a new campaign with /ww2:debug reset_campaign`);
}

/**
 * Operator reset: keep the built world, restore every Legion base to its
 * starting state (beacons re-placed when loaded), zero progress and stats.
 */
export async function resetCampaign() {
  S.campaign.gameOver = null;
  S.campaign.startTime = world.getAbsoluteTime();
  S.enemy = { progress: CONFIG.enemyNuke.startProgress, milestones: [], nukeLaunched: false };
  S.stats = { raidsRepelled: 0, outpostsCaptured: 0, planesDowned: 0, refineriesDestroyed: 0, soldiersLost: 0 };
  S.records = [];
  S.fallout = [];
  S.timers = { raidDebt: 0, patrolDebt: 0, bombingDebt: 0, counterDebt: 0 };
  S.compound.centrifuge = { dust: 0, fuel: 0, enriched: 0, progress: 0, running: false };
  S.log = [];
  const bases = S.capital ? [...S.outposts, S.capital] : S.outposts;
  for (const b of bases) {
    b.owner = "legion";
    b.refinery = "active";
    b.radarAlive = true;
    b.capture = 0;
    if (b.id === "capital") b.destroyed = false;
    if (b.built && b.origBeacons) {
      b.beacons = b.origBeacons.map((p) => ({ ...p }));
      b.beaconsLeft = b.beacons.length;
      await withLoaded(b.x, b.y ?? 64, b.z, (dim) => {
        for (const p of b.beacons) dim.setBlockType(p, "ww2:spawn_beacon");
        if (b.refineryPos) dim.setBlockType(b.refineryPos, "ww2:refinery_core");
        if (b.radar) dim.setBlockType(b.radar, "ww2:radar");
        if (b.flag) dim.setBlockPermutation(b.flag, BlockPermutation.resolve("ww2:capture_flag", { "ww2:captured": false }));
      });
    }
  }
  markDirty();
  saveState(true);
  titleAll("§6New campaign", `§7${CONFIG.faction.enemyName} is rebuilding`);
  logEvent("Campaign reset by an operator.", true);
}
