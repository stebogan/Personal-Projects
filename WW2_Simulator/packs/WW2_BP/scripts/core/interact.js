// Single "ww2:machine" block component; modules register a handler per block type.
import { guard } from "./util.js";

/** @type {Map<string, (player: import("@minecraft/server").Player, block: import("@minecraft/server").Block) => void>} */
const handlers = new Map();

export function onInteract(typeId, fn) {
  handlers.set(typeId, fn);
}

export function registerMachineComponent(registry) {
  registry.registerCustomComponent("ww2:machine", {
    onPlayerInteract: guard("machine interact", (ev) => {
      const h = handlers.get(ev.block.typeId);
      if (h && ev.player) h(ev.player, ev.block);
    }),
  });
}
