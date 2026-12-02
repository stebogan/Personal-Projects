// Villager soldiers (§7): recruitment, roles, whistle orders, medics.
import { world, system } from "@minecraft/server";
import { ActionFormData } from "@minecraft/server-ui";
import { CONFIG } from "../config.js";
import { S, markDirty } from "../core/state.js";
import { guard, countItem, takeItem, players, alive } from "../core/util.js";
import { hudLine } from "../core/hud.js";

export const SOLDIER = "ww2:ally_soldier";
const ROLES = ["rifleman", "gunner", "medic"];
const ORDERS = ["follow", "hold", "man"];
const VILLAGERS = new Set(["minecraft:villager_v2", "minecraft:villager"]);

function ownedCount(playerId) {
  return S.soldiers.byOwner[playerId] ?? 0;
}

async function recruit(player, villager) {
  const cost = CONFIG.soldiers.recruitCostEmeralds;
  if (ownedCount(player.id) >= CONFIG.soldiers.capPerPlayer) {
    hudLine(player, "recruit", `§cYou already command ${CONFIG.soldiers.capPerPlayer} soldiers.`, 60);
    return;
  }
  if (S.soldiers.total >= CONFIG.soldiers.capPerRealm) {
    hudLine(player, "recruit", `§cThe realm's army is at its limit (${CONFIG.soldiers.capPerRealm}).`, 60);
    return;
  }
  const form = new ActionFormData()
    .title("Recruitment Papers")
    .body(`Enlist this villager for §a${cost} emeralds§r.\nYou have ${countItem(player, "minecraft:emerald")}.\n\nChoose a role:`)
    .button("Rifleman\n§7ranged combat")
    .button("Gunner\n§7mans sentries & AA guns")
    .button("Medic\n§7heals nearby allies");
  let res;
  for (let i = 0; i < 10; i++) {
    res = await form.show(player);
    if (res.cancelationReason !== "UserBusy") break;
    await system.waitTicks(10);
  }
  if (!res || res.canceled || res.selection === undefined) return;
  if (!alive(villager)) return;
  if (countItem(player, "minecraft:emerald") < cost) {
    hudLine(player, "recruit", `§cNot enough emeralds (need ${cost}).`, 60);
    return;
  }
  if (!takeItem(player, "ww2:recruitment_papers", 1)) return;
  takeItem(player, "minecraft:emerald", cost);
  const role = ROLES[res.selection];
  const loc = villager.location;
  const dim = villager.dimension;
  villager.remove();
  const s = dim.spawnEntity(SOLDIER, loc, { spawnEvent: `ww2:as_${role}`, initialPersistence: true });
  s.setProperty("ww2:role", res.selection);
  s.setDynamicProperty("ww2:owner", player.id);
  s.setDynamicProperty("ww2:ownerName", player.name);
  try {
    s.getComponent("minecraft:tameable")?.tame(player);
  } catch {}
  s.triggerEvent("ww2:order_follow");
  s.nameTag = `${player.name}'s ${role}`;
  S.soldiers.byOwner[player.id] = ownedCount(player.id) + 1;
  S.soldiers.total++;
  markDirty();
  dim.spawnParticle("minecraft:villager_happy", { x: loc.x, y: loc.y + 1.5, z: loc.z });
  player.playSound("random.levelup");
  hudLine(player, "recruit", `§aA new ${role} reports for duty! (${ownedCount(player.id)}/${CONFIG.soldiers.capPerPlayer})`, 80);
}

function isOwner(s, player) {
  try {
    return s.getDynamicProperty("ww2:owner") === player.id;
  } catch {
    return false;
  }
}

function setOrder(s, order) {
  const role = ROLES[/** @type {number} */ (s.getProperty("ww2:role")) ?? 0];
  if (order === "man" && role !== "gunner") order = "follow"; // only gunners man stations
  if (order !== "man") {
    try {
      const mount = s.getComponent("minecraft:riding")?.entityRidingOn;
      mount?.getComponent("minecraft:rideable")?.ejectRider(s);
    } catch {}
  }
  s.triggerEvent(`ww2:order_${order}`);
  return order;
}

function whistle(player) {
  // Look at one soldier = order just that one; otherwise all of yours nearby.
  const looked = player.getEntitiesFromViewDirection({ maxDistance: 32, type: SOLDIER })[0]?.entity;
  let targets;
  if (looked && isOwner(looked, player)) targets = [looked];
  else targets = player.dimension.getEntities({ type: SOLDIER, location: player.location, maxDistance: 64 }).filter((s) => isOwner(s, player));
  if (!targets.length) {
    hudLine(player, "whistle", "§7No soldiers of yours within earshot.", 40);
    return;
  }
  const cur = /** @type {number} */ (targets[0].getProperty("ww2:order") ?? 0);
  const next = ORDERS[(cur + 1) % ORDERS.length];
  const applied = new Set();
  for (const s of targets) applied.add(setOrder(s, next));
  player.dimension.playSound("note.flute", player.location, { pitch: 1.8 });
  const label = { follow: "FOLLOW ME", hold: "HOLD POSITION", man: "MAN THE GUNS" };
  hudLine(player, "whistle", `§eOrder: ${[...applied].map((o) => label[o]).join(" / ")} §7(${targets.length} soldier${targets.length > 1 ? "s" : ""})`, 60);
}

function medicTick() {
  const seen = new Set();
  for (const p of players()) {
    for (const m of p.dimension.getEntities({ type: SOLDIER, location: p.location, maxDistance: 96 })) {
      if (seen.has(m.id) || m.getProperty("ww2:role") !== 2) continue;
      seen.add(m.id);
      const r = CONFIG.soldiers.medicHealRadius;
      for (const e of m.dimension.getEntities({ location: m.location, maxDistance: r, families: ["ww2_ally"] })) {
        const h = e.getComponent("minecraft:health");
        if (h && h.currentValue < h.effectiveMax) {
          h.setCurrentValue(Math.min(h.effectiveMax, h.currentValue + CONFIG.soldiers.medicHealAmount));
          e.dimension.spawnParticle("minecraft:heart_particle", { x: e.location.x, y: e.location.y + 2, z: e.location.z });
        }
      }
      for (const pl of m.dimension.getPlayers({ location: m.location, maxDistance: r })) {
        const h = pl.getComponent("minecraft:health");
        if (h && h.currentValue < h.effectiveMax) {
          pl.addEffect("regeneration", 60, { amplifier: 1, showParticles: true });
        }
      }
    }
  }
}

export function initSoldiers() {
  world.beforeEvents.playerInteractWithEntity.subscribe((ev) => {
    if (ev.itemStack?.typeId !== "ww2:recruitment_papers" || !VILLAGERS.has(ev.target.typeId)) return;
    ev.cancel = true;
    const p = ev.player, v = ev.target;
    system.run(() => recruit(p, v).catch((e) => console.warn(`[ww2] recruit: ${e}`)));
  });
  world.afterEvents.itemUse.subscribe(
    guard("whistle", (ev) => {
      if (ev.itemStack?.typeId === "ww2:whistle") whistle(ev.source);
    })
  );
  world.afterEvents.entityDie.subscribe(
    guard("soldier die", (ev) => {
      const s = ev.deadEntity;
      let owner, name;
      try {
        owner = s.getDynamicProperty("ww2:owner");
        name = s.nameTag;
      } catch {}
      if (typeof owner === "string") {
        S.soldiers.byOwner[owner] = Math.max(0, ownedCount(owner) - 1);
        S.soldiers.total = Math.max(0, S.soldiers.total - 1);
        S.stats.soldiersLost++;
        markDirty();
        const p = world.getEntity(owner);
        if (p) /** @type {any} */ (p).sendMessage(`§c${name || "One of your soldiers"} was killed in action.`);
      }
    }),
    { entityTypes: [SOLDIER] }
  );
  system.runInterval(guard("medics", medicTick), CONFIG.soldiers.medicIntervalTicks);
}
