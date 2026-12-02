// Actionbar HUD: enemy nuke progress is always shown; other systems can push
// short-lived lines (ammo counts, capture progress, plane gauges...).
import { system, world } from "@minecraft/server";
import { S } from "./state.js";
import { CONFIG } from "../config.js";

/** @type {Map<string, Map<string,{text:string, until:number}>>} playerId -> key -> line */
const lines = new Map();

/** Show `text` on a player's actionbar for `ticks` ticks under a key (replaces same key). */
export function hudLine(player, key, text, ticks = 30) {
  let m = lines.get(player.id);
  if (!m) lines.set(player.id, (m = new Map()));
  m.set(key, { text, until: system.currentTick + ticks });
}

function nukeBar() {
  const p = S.enemy.progress;
  const filled = Math.round(p / 10);
  const color = p >= 90 ? "§4" : p >= 75 ? "§c" : p >= 50 ? "§6" : "§e";
  return `${color}☢ ${CONFIG.faction.enemyShort} bomb ${"█".repeat(filled)}§8${"█".repeat(10 - filled)} ${color}${p.toFixed(1)}%`;
}

export function startHud() {
  system.runInterval(() => {
    const now = system.currentTick;
    const bar = S.campaign.gameOver ? "" : nukeBar();
    for (const p of world.getAllPlayers()) {
      const m = lines.get(p.id);
      const parts = [];
      if (m) {
        for (const [k, l] of m) {
          if (l.until < now) m.delete(k);
          else parts.push(l.text);
        }
      }
      parts.push(bar);
      try {
        p.onScreenDisplay.setActionBar(parts.join("\n"));
      } catch {}
    }
  }, CONFIG.hud.refreshTicks);
}
