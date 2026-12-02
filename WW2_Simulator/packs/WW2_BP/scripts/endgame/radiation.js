// Radiation (§12): carrying uranium hurts, fallout zones hurt, a full hazmat
// suit protects.
import { system, EntityDamageCause } from "@minecraft/server";
import { CONFIG } from "../config.js";
import { S } from "../core/state.js";
import { guard, players, dist, countItem } from "../core/util.js";
import { hudLine } from "../core/hud.js";
import { pruneFallout } from "./nuke.js";

const SUIT = ["ww2:hazmat_helmet", "ww2:hazmat_chest", "ww2:hazmat_legs", "ww2:hazmat_boots"];
const SLOTS = ["Head", "Chest", "Legs", "Feet"];

function hasSuit(p) {
  const eq = p.getComponent("minecraft:equippable");
  if (!eq) return false;
  return SLOTS.every((slot, i) => eq.getEquipment(/** @type {any} */ (slot))?.typeId === SUIT[i]);
}

function inFallout(loc) {
  return S.fallout.some((f) => dist(f, loc) <= f.r);
}

function tick() {
  pruneFallout();
  const R = CONFIG.radiation;
  for (const p of players()) {
    let dose = 0;
    for (const [id, w] of Object.entries(CONFIG.uranium.radiation)) dose += countItem(p, id) * w;
    const fall = inFallout(p.location);
    if (fall) dose += R.witherAt;
    if (dose <= 0) continue;
    if (hasSuit(p)) {
      if (fall) hudLine(p, "rad", "§a☢ Hazmat suit holding - fallout zone", 50);
      continue;
    }
    const dur = CONFIG.radiation.checkTicks + 20;
    if (dose >= R.hungerAt) p.addEffect("hunger", dur, { amplifier: 0, showParticles: false });
    if (dose >= R.weaknessAt) p.addEffect("weakness", dur, { amplifier: 0, showParticles: false });
    if (dose >= R.witherAt) p.addEffect("wither", dur, { amplifier: 0, showParticles: false });
    const ticks = Math.min(6, Math.ceil(dose / 3));
    for (let i = 0; i < ticks; i++) system.runTimeout(() => p.playSound("random.click", { pitch: 2, volume: 0.4 }), i * 5);
    hudLine(p, "rad", `§e☢ Radiation ${dose >= R.witherAt ? "§cSEVERE" : dose >= R.weaknessAt ? "§6HIGH" : "§elow"}§7 (dose ${dose})${fall ? " §c- FALLOUT" : ""}`, 50);
  }
  // Fallout hurts unprotected mobs near players too.
  for (const f of S.fallout) {
    const near = players().some((p) => dist(p.location, f) < f.r + 64);
    if (!near) continue;
    const dim = players()[0].dimension;
    for (let k = 0; k < 6; k++) {
      try {
        const a = Math.random() * Math.PI * 2, r = Math.random() * f.r;
        dim.spawnParticle("minecraft:falling_dust_top_snow_particle", { x: f.x + Math.cos(a) * r, y: f.y + 6, z: f.z + Math.sin(a) * r });
      } catch {}
    }
    try {
      for (const e of dim.getEntities({ location: f, maxDistance: f.r, excludeFamilies: ["inanimate", "ww2_marker"], excludeTypes: ["minecraft:player", "minecraft:item"] })) {
        e.applyDamage(R.falloutDamage, { cause: EntityDamageCause.wither });
      }
    } catch {}
  }
}

export function initRadiation() {
  system.runInterval(guard("radiation", tick), CONFIG.radiation.checkTicks);
}
