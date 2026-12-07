// WW2 Simulator - behavior pack entry point.
import { world, system } from "@minecraft/server";
import { loadState, startAutosave, saveState } from "./core/state.js";
import { startHud } from "./core/hud.js";
import { registerMachineComponent } from "./core/interact.js";
import { initWorldSetup, startCampaignIfNeeded } from "./world/setup.js";
import { initGuns } from "./combat/guns.js";
import { initExplosives } from "./combat/explosives.js";
import { initLegion } from "./legion/legion.js";
import { initSoldiers } from "./soldiers/soldiers.js";
import { initTurrets } from "./stations/turrets.js";
import { initNukeRace } from "./refinery/nukerace.js";
import { initStrategic } from "./strategic/sim.js";
import { initRadar } from "./warroom/radar.js";
import { initMapTable } from "./warroom/maptable.js";
import { initPlanes } from "./aircraft/planes.js";
import { initRadiation } from "./endgame/radiation.js";
import { initNukeBlock } from "./endgame/nuke.js";
import { initDebug, registerDebugCommands } from "./debug/debug.js";

// Custom block components and slash commands must be registered at startup.
system.beforeEvents.startup.subscribe((ev) => {
  const blocks = ev.blockComponentRegistry;
  registerMachineComponent(blocks);
  initLegion(blocks);
  initExplosives(blocks);
  initNukeBlock(blocks);
  registerDebugCommands(ev.customCommandRegistry);
});

// Subscribing to events is allowed early; reading world state is not.
initWorldSetup();
initGuns();
initSoldiers();
initTurrets();
initNukeRace();
initStrategic();
initRadar();
initPlanes();
initRadiation();
initDebug();

world.afterEvents.worldLoad.subscribe(() => {
  loadState();
  startAutosave();
  startHud();
  initMapTable();
  startCampaignIfNeeded();
  console.warn("[ww2] WW2 Simulator loaded");
});

system.beforeEvents.shutdown.subscribe(() => {
  try {
    saveState(true);
  } catch {}
});
