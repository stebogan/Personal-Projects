// Activity log (War Room) + broadcast + verbose debug logging.
import { world } from "@minecraft/server";
import { S, markDirty } from "./state.js";
import { CONFIG } from "../config.js";

/** Add an entry to the War Room activity log. */
export function logEvent(msg, broadcast = false) {
  const day = Math.floor(world.getAbsoluteTime() / 24000);
  S.log.unshift({ t: day, m: msg });
  if (S.log.length > CONFIG.map.logLength) S.log.length = CONFIG.map.logLength;
  markDirty();
  if (broadcast) world.sendMessage(`§6[War Room]§r ${msg}`);
}

export function broadcast(msg) {
  world.sendMessage(msg);
}

export function debugLog(msg) {
  if (S.debug.verbose) {
    console.warn(`[ww2] ${msg}`);
    for (const p of world.getAllPlayers()) if (p.hasTag("ww2_debug")) p.sendMessage(`§8[dbg] ${msg}`);
  }
}

/** Title to everybody. */
export function titleAll(title, subtitle = "") {
  for (const p of world.getAllPlayers()) {
    try {
      p.onScreenDisplay.setTitle(title, { subtitle, fadeInDuration: 10, stayDuration: 70, fadeOutDuration: 20 });
    } catch {}
  }
}

export function soundAll(id, pitch = 1) {
  for (const p of world.getAllPlayers()) {
    try {
      p.playSound(id, { pitch });
    } catch {}
  }
}
