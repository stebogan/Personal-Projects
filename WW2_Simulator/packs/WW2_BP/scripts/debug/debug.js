// Operator debug tools: /ww2:debug <action> [value], /scriptevent ww2:debug <action> [value],
// and the "WW2 Debug Menu" item.
import { world, system, CommandPermissionLevel, CustomCommandParamType, CustomCommandStatus } from "@minecraft/server";
import { ActionFormData, ModalFormData } from "@minecraft/server-ui";
import { S, markDirty, saveState } from "../core/state.js";
import { giveItem, isOperator, overworld, guard } from "../core/util.js";
import { spawnRaid, spawnEnemyPlane } from "../strategic/sim.js";
import { addEnemyProgress } from "../refinery/nukerace.js";
import { revealMap } from "../warroom/maptable.js";
import { buildCompound } from "../world/setup.js";
import { resetCampaign, statsText, victory } from "../endgame/endgame.js";

export const ACTIONS = ["menu", "status", "reveal", "nuke_progress", "raid", "air_raid", "kit", "tp", "verbose", "rebuild_compound", "rebuild_bases",
  "reset_campaign", "win"];

const KITS = {
  1: [["ww2:bolt_rifle", 1], ["ww2:pistol", 1], ["ww2:rifle_round", 128], ["ww2:grenade", 8], ["minecraft:iron_pickaxe", 1],
    ["minecraft:iron_chestplate", 1], ["minecraft:bread", 16], ["ww2:whistle", 1], ["ww2:recruitment_papers", 4], ["minecraft:emerald", 20]],
  2: [["ww2:semi_rifle", 1], ["ww2:satchel_charge", 6], ["ww2:sentry_kit", 2], ["ww2:mg_belt", 8], ["ww2:aa_shell", 8], ["minecraft:tnt", 8]],
  3: [["ww2:scoped_ar", 1], ["ww2:hazmat_helmet", 1], ["ww2:hazmat_chest", 1], ["ww2:hazmat_legs", 1], ["ww2:hazmat_boots", 1],
    ["minecraft:diamond_pickaxe", 1], ["ww2:raw_uranium", 16]],
  4: [["ww2:bomb_core", 1], ["ww2:bomb_casing", 1], ["ww2:nuke", 1], ["ww2:plane_fuel", 8], ["ww2:aircraft_bomb", 6],
    ["ww2:enriched_uranium", 8]],
};

function tpTargets() {
  const list = [{ name: "Compound HQ", x: 0, z: 30 }];
  for (const o of S.outposts) list.push({ name: `${o.name} (${o.owner})`, x: o.x, z: o.z });
  if (S.capital) list.push({ name: "Legion Capital", x: S.capital.x, z: S.capital.z });
  return list;
}

function teleportTo(player, t) {
  const y = 200;
  player.addEffect("slow_falling", 400, { showParticles: false });
  player.teleport({ x: t.x + 0.5, y, z: t.z + 0.5 }, { dimension: overworld() });
  player.sendMessage(`§7Teleported above ${t.name}. Slow falling applied.`);
}

/** Run an action. `player` may be undefined (scriptevent from console). */
export function runAction(action, value, player) {
  const say = (m) => (player ? player.sendMessage(m) : console.warn(m));
  switch (action) {
    case "menu":
      if (player) debugMenu(player);
      break;
    case "status":
      say(`§6[ww2] schema ${S.schema}, day ${((world.getAbsoluteTime() - S.campaign.startTime) / 24000).toFixed(2)}, enemy ${S.enemy.progress.toFixed(1)}%, ` +
        `records ${S.records.length}, game over: ${S.campaign.gameOver ?? "no"}\n${statsText()}\n` +
        `Capital: ${S.capital?.x}, ${S.capital?.z}\nBytes used: ${world.getDynamicPropertyTotalByteCount()}`);
      break;
    case "reveal":
      revealMap();
      say("§aMap revealed, all bases discovered.");
      break;
    case "nuke_progress": {
      const v = Math.max(0, Math.min(100, Number(value ?? 50)));
      addEnemyProgress(v - S.enemy.progress);
      say(`§aEnemy nuke progress set to ${v}%.`);
      break;
    }
    case "raid": {
      const r = spawnRaid("compound", value ? Number(value) : undefined);
      if (r && player) {
        // drop it 150 blocks from the player so it materializes soon
        const a = Math.random() * Math.PI * 2;
        r.x = player.location.x + Math.cos(a) * 110;
        r.z = player.location.z + Math.sin(a) * 110;
        r.tx = player.location.x;
        r.tz = player.location.z;
        markDirty();
      }
      say(r ? `§aRaid ${r.id} (${r.strength}) spawned.` : "§cNo Legion beacons left to raid from.");
      break;
    }
    case "air_raid": {
      const r = spawnEnemyPlane(value === "patrol" ? "patrol" : "bomb");
      if (r && player) {
        r.x = player.location.x + 200;
        r.z = player.location.z;
        markDirty();
      }
      say(r ? `§aEnemy ${r.type} inbound.` : "§cCould not spawn.");
      break;
    }
    case "kit": {
      if (!player) break;
      const tier = Math.max(1, Math.min(4, Number(value ?? 1)));
      for (const [id, n] of KITS[tier]) giveItem(player, id, n);
      say(`§aTier ${tier} kit given.`);
      break;
    }
    case "tp": {
      if (!player) break;
      const list = tpTargets();
      const i = Number(value ?? 0);
      if (list[i]) teleportTo(player, list[i]);
      else say(list.map((t, k) => `${k}: ${t.name} @ ${t.x}, ${t.z}`).join("\n"));
      break;
    }
    case "verbose":
      S.debug.verbose = !S.debug.verbose;
      if (player) {
        if (S.debug.verbose) player.addTag("ww2_debug");
        else player.removeTag("ww2_debug");
      }
      markDirty();
      say(`§7Verbose logging ${S.debug.verbose ? "ON" : "OFF"}.`);
      break;
    case "rebuild_bases": {
      // Re-run every Legion base that was already built; each rebuild happens
      // the next time a player is near it (same floor level, no duplicates).
      const bases = S.capital ? [...S.outposts, S.capital] : S.outposts;
      let n = 0;
      for (const b of bases) if (b.built) {
        if (b.buildComplete) b.everCompleted = true; // repair, don't reset it
        b.buildComplete = false;
        n++;
      }
      markDirty();
      say(`§7${n} base(s) will be repaired when a player next comes near them.`);
      break;
    }
    case "rebuild_compound":
      buildCompound();
      say("§7Rebuilding the compound...");
      break;
    case "reset_campaign":
      resetCampaign().then(() => say("§aCampaign reset."));
      break;
    case "win":
      victory("Debug victory.");
      break;
    default:
      say(`§cUnknown action. Use one of: ${ACTIONS.join(", ")}`);
  }
  saveState();
}

async function show(player, form) {
  for (let i = 0; i < 10; i++) {
    const r = await form.show(player);
    if (r.cancelationReason !== "UserBusy") return r;
    await system.waitTicks(10);
  }
  return undefined;
}

export async function debugMenu(player) {
  if (!isOperator(player)) {
    player.sendMessage("§cOperators only.");
    return;
  }
  const items = [
    ["Status", "status"], ["Reveal map", "reveal"], ["Set enemy nuke progress...", "nuke_progress"], ["Spawn raid near me", "raid"],
    ["Spawn bombing run", "air_raid"], ["Give tier kit...", "kit"], ["Teleport to base...", "tp"], ["Toggle verbose logging", "verbose"],
    ["Rebuild compound", "rebuild_compound"], ["Repair Legion bases", "rebuild_bases"], ["Reset campaign", "reset_campaign"],
  ];
  const f = new ActionFormData().title("WW2 Debug");
  for (const [label] of items) f.button(label);
  const r = await show(player, f);
  if (!r || r.canceled || r.selection === undefined) return;
  const action = items[r.selection][1];
  if (action === "nuke_progress") {
    const m = await show(player, new ModalFormData().title("Enemy nuke progress").slider("Percent", 0, 100, { valueStep: 1, defaultValue: Math.round(S.enemy.progress) }));
    if (m && !m.canceled) runAction(action, String(m.formValues?.[0] ?? 50), player);
  } else if (action === "kit") {
    const m = await show(player, new ActionFormData().title("Kit").button("Tier 1 (iron)").button("Tier 2").button("Tier 3 (diamond)").button("Bomb parts"));
    if (m && !m.canceled && m.selection !== undefined) runAction(action, String(m.selection + 1), player);
  } else if (action === "tp") {
    const list = tpTargets();
    const tf = new ActionFormData().title("Teleport");
    for (const t of list) tf.button(t.name);
    const m = await show(player, tf);
    if (m && !m.canceled && m.selection !== undefined) runAction(action, String(m.selection), player);
  } else if (action === "reset_campaign") {
    const m = await show(player, new ActionFormData().title("Reset campaign?").body("Progress, stats and outpost ownership will be reset.").button("Yes, reset").button("Cancel"));
    if (m && m.selection === 0) runAction(action, undefined, player);
  } else runAction(action, undefined, player);
}

/** Register /ww2:debug during startup. */
export function registerDebugCommands(registry) {
  registry.registerEnum("ww2:debug_action", ACTIONS);
  registry.registerCommand(
    {
      name: "ww2:debug",
      description: "WW2 Simulator operator debug tools",
      permissionLevel: CommandPermissionLevel.GameDirectors,
      mandatoryParameters: [{ type: CustomCommandParamType.Enum, name: "ww2:debug_action" }],
      optionalParameters: [{ type: CustomCommandParamType.String, name: "value" }],
    },
    (origin, action, value) => {
      const src = origin.sourceEntity;
      const player = src?.typeId === "minecraft:player" ? /** @type {import("@minecraft/server").Player} */ (src) : undefined;
      system.run(() => runAction(action, value, player));
      return { status: CustomCommandStatus.Success };
    }
  );
}

export function initDebug() {
  system.afterEvents.scriptEventReceive.subscribe(
    guard("scriptevent", (ev) => {
      if (ev.id !== "ww2:debug") return;
      const [action, value] = ev.message.trim().split(/\s+/);
      const src = ev.sourceEntity;
      const player = src?.typeId === "minecraft:player" ? /** @type {import("@minecraft/server").Player} */ (src) : undefined;
      runAction(action || "status", value, player);
    })
  );
  world.afterEvents.itemUse.subscribe(
    guard("debug item", (ev) => {
      if (ev.itemStack?.typeId === "ww2:debug_tool") debugMenu(ev.source).catch((e) => console.warn(e));
    })
  );
}
