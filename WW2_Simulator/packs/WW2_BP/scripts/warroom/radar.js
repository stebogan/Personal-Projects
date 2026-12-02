// Radar network (§10.1): which radars are alive, destruction and rebuilding.
import { world } from "@minecraft/server";
import { CONFIG } from "../config.js";
import { S, markDirty } from "../core/state.js";
import { logEvent } from "../core/log.js";
import { guard, dist2D } from "../core/util.js";
import { onInteract } from "../core/interact.js";
import { hudLine } from "../core/hud.js";

/** @param {string} baseId "compound" or an outpost/capital id */
export function onRadarDestroyed(baseId, silent = false) {
  if (baseId === "compound") {
    if (!S.compound.radar?.alive) return;
    S.compound.radar.alive = false;
    markDirty();
    if (!silent) logEvent("The compound RADAR TOWER was destroyed! The map is blind until it is rebuilt.", true);
    else logEvent("Radar contact with the compound lost.");
    return;
  }
  const b = baseId === "capital" ? S.capital : S.outposts.find((o) => o.id === baseId);
  if (!b || !b.radarAlive) return;
  b.radarAlive = false;
  markDirty();
  logEvent(`Radar at ${b.name} destroyed.`, !silent);
}

function findRadarOwner(loc) {
  // Compound: anywhere inside the walls
  const H = CONFIG.world.compoundSize / 2;
  if (Math.abs(loc.x) < H && Math.abs(loc.z) < H) return "compound";
  const o = S.outposts.find((x) => x.built && dist2D(x, loc) < CONFIG.world.outpostSize);
  return o?.id;
}

export function initRadar() {
  world.afterEvents.playerPlaceBlock.subscribe(
    guard("radar place", (ev) => {
      if (ev.block.typeId !== "ww2:radar") return;
      const owner = findRadarOwner(ev.block.location);
      const loc = { ...ev.block.location };
      if (owner === "compound") {
        S.compound.radar = { alive: true, pos: loc };
        logEvent(`${ev.player.name} rebuilt the compound radar. Coverage restored.`, true);
      } else if (owner) {
        const o = S.outposts.find((x) => x.id === owner);
        if (o && o.owner === "allied") {
          o.radar = loc;
          o.radarAlive = true;
          logEvent(`${ev.player.name} restored the radar at ${o.name}.`, true);
        } else hudLine(ev.player, "radar", "§cThis outpost is still held by the Legion.", 60);
      } else hudLine(ev.player, "radar", "§7Radar must be placed inside the compound or a captured outpost.", 60);
      markDirty();
    })
  );
  world.afterEvents.playerBreakBlock.subscribe(
    guard("radar break", (ev) => {
      if (ev.brokenBlockPermutation.type.id !== "ww2:radar") return;
      const loc = ev.block.location;
      if (S.compound.radar?.pos && dist2D(S.compound.radar.pos, loc) < 1 && S.compound.radar.pos.y === loc.y) onRadarDestroyed("compound");
      for (const b of S.capital ? [...S.outposts, S.capital] : S.outposts)
        if (b.radar && b.radar.x === loc.x && b.radar.y === loc.y && b.radar.z === loc.z) onRadarDestroyed(b.id);
    })
  );
  onInteract("ww2:radar", (p, block) => {
    const owner = findRadarOwner(block.location);
    const allied = owner === "compound" || S.outposts.find((o) => o.id === owner)?.owner === "allied";
    hudLine(p, "radar", allied ? `§aRadar online - coverage radius ${CONFIG.radar.radius} blocks.` : "§cEnemy radar. Destroy it with explosives or mine it out.", 60);
  });
}
