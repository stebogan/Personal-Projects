// Blueprints: the allied compound (200x200), Grey Legion outposts (64x64) and
// the capital (128x128). All coordinates are relative to a center (cx, gy, cz)
// where gy is the floor level (players stand at gy).
import { ItemStack } from "@minecraft/server";
import { Plan } from "./builder.js";
import { CONFIG } from "../config.js";
import { spawnTurret } from "../stations/turrets.js";
import { spawnPlane } from "../aircraft/planes.js";
import { spawnLegion } from "../legion/legion.js";

const STONE = "minecraft:stone_bricks";
const AIR = "minecraft:air";
const SOFT = [
  "minecraft:air", "minecraft:water", "minecraft:flowing_water", "minecraft:lava", "minecraft:flowing_lava",
  "minecraft:oak_leaves", "minecraft:spruce_leaves", "minecraft:birch_leaves", "minecraft:jungle_leaves",
  "minecraft:acacia_leaves", "minecraft:dark_oak_leaves", "minecraft:mangrove_leaves", "minecraft:cherry_leaves",
  "minecraft:azalea_leaves", "minecraft:snow_layer", "minecraft:short_grass", "minecraft:tall_grass",
];

/** Level a square site: clear above, fill holes below, top with `top`. */
function levelSite(P, cx, gy, cz, half, top = "minecraft:grass_block", height = 30) {
  P.fill(cx - half, gy, cz - half, cx + half - 1, gy + height, cz + half - 1, AIR);
  P.fill(cx - half, gy - 8, cz - half, cx + half - 1, gy - 2, cz + half - 1, "minecraft:dirt", undefined, SOFT);
  P.fill(cx - half, gy - 1, cz - half, cx + half - 1, gy - 1, cz + half - 1, top);
}

function chest(P, x, y, z, items, facing = "south") {
  P.set(x, y, z, "minecraft:chest", { "minecraft:cardinal_direction": facing });
  P.fn(x, y, z, (dim) => {
    const inv = dim.getBlock({ x, y, z })?.getComponent("minecraft:inventory")?.container;
    if (!inv) return;
    let slot = 0;
    for (const [id, n] of items) {
      let left = n;
      while (left > 0 && slot < inv.size) {
        const st = new ItemStack(id, 1);
        const c = Math.min(left, st.maxAmount);
        st.amount = c;
        inv.setItem(slot++, st);
        left -= c;
      }
    }
  });
}

function sign(P, x, y, z, text, facing = "south") {
  const dir = { north: 2, south: 3, west: 4, east: 5 }[facing];
  P.set(x, y, z, "minecraft:wall_sign", { facing_direction: dir });
  P.fn(x, y, z, (dim) => {
    try {
      dim.getBlock({ x, y, z })?.getComponent("minecraft:sign")?.setText(text);
    } catch {}
  });
}

function bed(P, x, y, z) {
  // Foot at z, head at z-1 (facing north = direction 2)
  P.set(x, y, z, "minecraft:bed", { direction: 2, head_piece_bit: false });
  P.set(x, y, z - 1, "minecraft:bed", { direction: 2, head_piece_bit: true });
}

function lamp(P, x, y, z) {
  P.set(x, y, z, "minecraft:oak_fence");
  P.set(x, y + 1, z, "minecraft:oak_fence");
  P.set(x, y + 2, z, "minecraft:lantern");
}

// =============================================================================
// Allied compound
// =============================================================================
/**
 * @returns {{plan: Plan, info: any}}
 */
export function compoundPlan(cx, gy, cz) {
  const P = new Plan();
  const H = CONFIG.world.compoundSize / 2; // 100
  const WH = CONFIG.world.compoundWallHeight;
  /** @type {any} */
  const info = { spawn: { x: cx, y: gy, z: cz + 33 }, sentries: [], aa: [], radar: null, hangar: null, pad: null };

  levelSite(P, cx, gy, cz, H, "minecraft:grass_block", 34);

  // ---- perimeter wall (2 thick) with north & south gates --------------------
  for (const t of [0, 1]) P.walls(cx - H + t, gy, cz - H + t, cx + H - 1 - t, gy + WH - 1, cz + H - 1 - t, STONE);
  P.fill(cx - H, gy + WH, cz - H, cx + H - 1, gy + WH, cz - H, "minecraft:stone_brick_wall");
  P.fill(cx - H, gy + WH, cz + H - 1, cx + H - 1, gy + WH, cz + H - 1, "minecraft:stone_brick_wall");
  P.fill(cx - H, gy + WH, cz - H, cx - H, gy + WH, cz + H - 1, "minecraft:stone_brick_wall");
  P.fill(cx + H - 1, gy + WH, cz - H, cx + H - 1, gy + WH, cz + H - 1, "minecraft:stone_brick_wall");
  for (const gz of [cz - H, cz + H - 2]) P.fill(cx - 4, gy, gz, cx + 3, gy + 4, gz + 1, AIR);

  // ---- corner & gate towers with sentries ---------------------------------
  const towers = [
    [cx - H, cz - H], [cx + H - 6, cz - H], [cx - H, cz + H - 6], [cx + H - 6, cz + H - 6],
    [cx - 11, cz - H], [cx + 5, cz + H - 6],
  ];
  for (const [tx, tz] of towers) {
    P.fill(tx, gy, tz, tx + 5, gy + WH + 2, tz + 5, STONE);
    P.fill(tx + 1, gy + WH + 3, tz + 1, tx + 4, gy + WH + 3, tz + 4, AIR);
    P.walls(tx, gy + WH + 3, tz, tx + 5, gy + WH + 3, tz + 5, "minecraft:sandstone_wall");
    // ladder up the inside face
    const lx = tx + 2;
    const lz = tz < cz ? tz + 6 : tz - 1;
    P.fill(lx, gy, lz, lx, gy + WH + 2, lz, "minecraft:ladder", { facing_direction: tz < cz ? 3 : 2 });
    const pos = { x: tx + 2.5, y: gy + WH + 3, z: tz + 2.5 };
    info.sentries.push(pos);
    P.fn(tx + 2, gy + WH + 3, tz + 2, (dim) => spawnTurret(dim, "ww2:sentry", pos, "allied", "compound"));
  }

  // ---- roads ---------------------------------------------------------------
  P.fill(cx - 2, gy - 1, cz - H, cx + 1, gy - 1, cz + H - 1, "minecraft:gravel");
  P.fill(cx - H, gy - 1, cz - 2, cx + H - 1, gy - 1, cz + 1, "minecraft:gravel");
  for (let d = -90; d <= 90; d += 15) {
    if (Math.abs(d) < 40 || (d >= 50 && d <= 70)) continue;
    lamp(P, cx + 3, gy, cz + d);
    lamp(P, cx + d, gy, cz + 3);
  }

  // ---- HQ & War Room -------------------------------------------------------
  const T = CONFIG.map.tableSize / 2; // 32
  const hq = T + 4; // 36
  P.fill(cx - hq, gy - 1, cz - hq, cx + hq - 1, gy - 1, cz + hq - 1, "minecraft:polished_andesite");
  P.walls(cx - hq, gy, cz - hq, cx + hq - 1, gy + 13, cz + hq - 1, "minecraft:polished_deepslate");
  P.fill(cx - hq, gy + 14, cz - hq, cx + hq - 1, gy + 14, cz + hq - 1, "minecraft:dark_oak_planks");
  for (let x = -hq + 4; x < hq; x += 8)
    for (let z = -hq + 4; z < hq; z += 8) P.set(cx + x, gy + 14, cz + z, "minecraft:sea_lantern");
  // windows
  for (let k = -hq + 4; k < hq - 4; k += 6) {
    P.fill(cx + k, gy + 8, cz - hq, cx + k + 2, gy + 10, cz - hq, "minecraft:glass_pane");
    P.fill(cx - hq, gy + 8, cz + k, cx - hq, gy + 10, cz + k + 2, "minecraft:glass_pane");
    P.fill(cx + hq - 1, gy + 8, cz + k, cx + hq - 1, gy + 10, cz + k + 2, "minecraft:glass_pane");
  }
  // door (south side)
  P.fill(cx - 2, gy, cz + hq - 1, cx + 1, gy + 3, cz + hq - 1, AIR);
  // the map table surface (raised 1): starts as "unknown" black
  P.fill(cx - T, gy, cz - T, cx + T - 1, gy, cz + T - 1, "minecraft:black_concrete");
  // viewing balcony around the room at +6, with ladders
  const bal = gy + 6;
  P.fill(cx - hq + 1, bal, cz - hq + 1, cx + hq - 2, bal, cz - hq + 3, "minecraft:spruce_planks");
  P.fill(cx - hq + 1, bal, cz + hq - 4, cx + hq - 2, bal, cz + hq - 2, "minecraft:spruce_planks");
  P.fill(cx - hq + 1, bal, cz - hq + 1, cx - hq + 3, bal, cz + hq - 2, "minecraft:spruce_planks");
  P.fill(cx + hq - 4, bal, cz - hq + 1, cx + hq - 2, bal, cz + hq - 2, "minecraft:spruce_planks");
  P.fill(cx - hq + 4, bal + 1, cz - hq + 4, cx + hq - 5, bal + 1, cz - hq + 4, "minecraft:spruce_fence");
  P.fill(cx - hq + 4, bal + 1, cz + hq - 5, cx + hq - 5, bal + 1, cz + hq - 5, "minecraft:spruce_fence");
  P.fill(cx - hq + 4, bal + 1, cz - hq + 4, cx - hq + 4, bal + 1, cz + hq - 5, "minecraft:spruce_fence");
  P.fill(cx + hq - 5, bal + 1, cz - hq + 4, cx + hq - 5, bal + 1, cz + hq - 5, "minecraft:spruce_fence");
  for (const lx of [cx - hq + 2, cx + hq - 3])
    P.fill(lx, gy, cz + hq - 2, lx, bal, cz + hq - 2, "minecraft:ladder", { facing_direction: 2 });
  // consoles: floor level by the door, and on the north balcony
  info.consoles = [
    { x: cx - 4, y: gy, z: cz + hq - 2 },
    { x: cx + 3, y: gy, z: cz + hq - 2 },
    { x: cx, y: bal + 1, z: cz - hq + 2 },
  ];
  for (const c of info.consoles) P.set(c.x, c.y, c.z, "ww2:war_room_console");
  sign(P, cx - 4, gy + 1, cz + hq - 2, "WAR ROOM\nMap controls\n& activity log", "north");
  // respawn beds along the west margin
  for (let z = -24; z <= 24; z += 6) bed(P, cx - hq + 2, gy, cz + z);
  info.mapOrigin = { x: cx - T, y: gy, z: cz - T };

  // ---- Armory ---------------------------------------------------------------
  const ax = cx + 50, az = cz - 62;
  P.fill(ax, gy - 1, az, ax + 29, gy - 1, az + 23, "minecraft:spruce_planks");
  P.walls(ax, gy, az, ax + 29, gy + 5, az + 23, STONE);
  P.fill(ax, gy + 6, az, ax + 29, gy + 6, az + 23, "minecraft:spruce_slab");
  P.fill(ax + 13, gy, az + 23, ax + 16, gy + 3, az + 23, AIR);
  for (let x = 4; x < 28; x += 8) P.set(ax + x, gy + 5, az + 12, "minecraft:lantern", { hanging: true });
  const racks = [
    ["ww2:weapon_rack", "TIER 1\nBolt-Action Rifle\n(iron)"],
    ["ww2:weapon_rack", "TIER 1\nPistol & Grenade\n(iron+gunpowder)"],
    ["ww2:weapon_rack_empty", "TIER 2\nSemi-Auto Rifle\niron+redstone+gp"],
    ["ww2:weapon_rack_empty", "TIER 2\nSatchel Charge\nTNT+string"],
    ["ww2:weapon_rack_empty", "TIER 3\nScoped Rifle\ndiamond+glass"],
    ["ww2:weapon_rack_empty", "TIER 3\nHazmat Suit\niron+leather"],
  ];
  racks.forEach(([block, text], i) => {
    const x = ax + 3 + i * 4;
    P.fill(x, gy, az + 1, x + 1, gy + 2, az + 1, block);
    sign(P, x, gy + 3, az + 1, text.replace(/\n/g, "\n"), "south");
  });
  chest(P, ax + 5, gy, az + 20, [["ww2:bolt_rifle", 3], ["ww2:rifle_round", 64], ["minecraft:bread", 16]]);
  chest(P, ax + 9, gy, az + 20, [["ww2:mg_belt", 4], ["ww2:aa_shell", 6], ["ww2:recruitment_papers", 4],
    ["ww2:whistle", 2]]);
  sign(P, ax + 7, gy + 1, az + 22, "AMMO\nCopper + gunpowder\n= 16 rounds", "north");

  // ---- Refinery ---------------------------------------------------------------
  const rx = cx - 80, rz = cz - 62;
  P.fill(rx, gy - 1, rz, rx + 29, gy - 1, rz + 23, "minecraft:iron_block");
  P.walls(rx, gy, rz, rx + 29, gy + 6, rz + 23, "minecraft:polished_blackstone_bricks");
  P.fill(rx, gy + 7, rz, rx + 29, gy + 7, rz + 23, "minecraft:polished_blackstone_slab");
  P.fill(rx + 13, gy, rz + 23, rx + 16, gy + 3, rz + 23, AIR);
  for (let x = 4; x < 28; x += 8) P.set(rx + x, gy + 6, rz + 12, "minecraft:lantern", { hanging: true });
  const machines = [
    ["ww2:crusher", "1. CRUSHER\nRaw Uranium\n-> Dust"],
    ["ww2:centrifuge", "2. CENTRIFUGE\nDust + coal\n-> Enriched"],
    ["ww2:fuel_still", "FUEL STILL\ncoal/charcoal\n-> Plane Fuel"],
    ["ww2:bomb_bay", "3. BOMB BAY\nCore + Casing\n-> Atomic Bomb"],
  ];
  info.machines = {};
  machines.forEach(([block, text], i) => {
    const x = rx + 4 + i * 6;
    P.set(x, gy, rz + 1, block);
    sign(P, x, gy + 1, rz + 1, text, "south");
    info.machines[block] = { x, y: gy, z: rz + 1 };
  });
  chest(P, rx + 4, gy, rz + 20, [["minecraft:coal", 16]]);

  // ---- Radar tower -------------------------------------------------------------
  const tx = cx + 70, tz = cz + 20;
  P.fill(tx - 1, gy, tz - 1, tx + 1, gy + 11, tz + 1, "minecraft:iron_block");
  P.fill(tx - 2, gy + 12, tz - 2, tx + 2, gy + 12, tz + 2, "minecraft:smooth_stone");
  P.walls(tx - 2, gy + 13, tz - 2, tx + 2, gy + 13, tz + 2, "minecraft:iron_bars");
  P.set(tx, gy + 13, tz, "ww2:radar");
  P.fill(tx, gy, tz + 2, tx, gy + 12, tz + 2, "minecraft:ladder", { facing_direction: 3 });
  P.set(tx, gy + 13, tz + 2, AIR);
  info.radar = { x: tx, y: gy + 13, z: tz };

  // ---- AA position ----------------------------------------------------------------
  const aax = cx - 70, aaz = cz + 20;
  P.walls(aax - 3, gy, aaz - 3, aax + 3, gy, aaz + 3, "ww2:sandbags");
  P.set(aax, gy, aaz + 3, AIR);
  const aaPos = { x: aax + 0.5, y: gy, z: aaz + 0.5 };
  info.aa.push(aaPos);
  P.fn(aax, gy, aaz, (dim) => spawnTurret(dim, "ww2:aa_gun", aaPos, "allied", "compound"));
  chest(P, aax + 2, gy, aaz - 2, [["ww2:aa_shell", 8]]);

  // ---- Airstrip + hangar --------------------------------------------------------------
  const rwz = cz + 56;
  P.fill(cx - 92, gy - 1, rwz, cx + 92, gy - 1, rwz + 9, "minecraft:gray_concrete");
  for (let x = -90; x < 90; x += 6) P.fill(cx + x, gy - 1, rwz + 4, cx + x + 2, gy - 1, rwz + 5, "minecraft:white_concrete");
  const hx = cx - 90, hz = cz + 70;
  P.fill(hx, gy - 1, hz, hx + 29, gy - 1, hz + 25, "minecraft:smooth_stone");
  P.walls(hx, gy, hz, hx + 29, gy + 8, hz + 25, "minecraft:iron_block");
  P.fill(hx, gy + 9, hz, hx + 29, gy + 9, hz + 25, "minecraft:smooth_stone_slab");
  P.fill(hx + 2, gy, hz, hx + 27, gy + 7, hz, AIR); // open front facing the runway
  info.hangar = { x: hx + 15, y: gy, z: hz + 12 };
  P.set(hx + 27, gy, hz + 23, "ww2:hangar_console");
  sign(P, hx + 26, gy + 1, hz + 24, "HANGAR\nRebuild planes\nat the console", "north");
  const fighterPos = { x: hx + 8.5, y: gy, z: hz + 12.5 };
  const bomberPos = { x: hx + 20.5, y: gy, z: hz + 12.5 };
  info.planes = [fighterPos, bomberPos];
  P.fn(hx + 8, gy, hz + 12, (dim) => spawnPlane(dim, "ww2:fighter", fighterPos, "allied", "compound", 180));
  P.fn(hx + 20, gy, hz + 12, (dim) => spawnPlane(dim, "ww2:bomber", bomberPos, "allied", "compound", 180));
  // refuel / rearm pad + supply chests
  const px = cx - 54, pz = cz + 72;
  P.fill(px - 2, gy - 1, pz - 2, px + 2, gy - 1, pz + 2, "ww2:refuel_pad");
  chest(P, px + 4, gy, pz, [["ww2:plane_fuel", 8], ["ww2:aircraft_bomb", 6], ["ww2:mg_belt", 3]]);
  P.fill(px + 5, gy, pz, px + 5, gy + 1, pz, "minecraft:iron_block");
  sign(P, px + 4, gy + 1, pz, "REFUEL/REARM\nPark on the pad.\nChests resupply", "west");
  info.pad = { x: px, y: gy - 1, z: pz };

  // ---- Mine entrance -----------------------------------------------------------------
  const mx = cx + 72, mz = cz + 72;
  P.walls(mx - 3, gy, mz - 3, mx + 3, gy + 4, mz + 3, "minecraft:spruce_planks");
  P.fill(mx - 3, gy + 5, mz - 3, mx + 3, gy + 5, mz + 3, "minecraft:spruce_slab");
  P.fill(mx, gy, mz + 3, mx, gy + 2, mz + 3, AIR);
  const bottom = -50;
  P.fill(mx - 4, bottom, mz - 4, mx + 4, bottom + 3, mz + 4, AIR);
  P.fill(mx - 4, bottom - 1, mz - 4, mx + 4, bottom - 1, mz + 4, "minecraft:cobblestone");
  P.fill(mx - 1, bottom, mz - 1, mx + 1, gy - 1, mz + 1, AIR);
  P.fill(mx - 1, bottom, mz - 2, mx + 1, gy - 1, mz - 2, "minecraft:cobblestone");
  P.fill(mx, bottom, mz - 1, mx, gy - 1, mz - 1, "minecraft:ladder", { facing_direction: 3 });
  for (const [dx, dz] of [[-4, -4], [4, -4], [-4, 4], [4, 4]]) P.set(mx + dx, bottom + 2, mz + dz, "minecraft:glowstone");
  for (let y = bottom + 8; y < gy - 4; y += 10) P.set(mx + 1, y, mz - 1, "minecraft:glowstone");
  sign(P, mx + 1, gy + 1, mz + 2, "MINE SHAFT\nUranium is found\nwith diamonds", "north");

  return { plan: P, info };
}

// =============================================================================
// Grey Legion outpost
// =============================================================================
export function outpostPlan(cx, gy, cz, rec) {
  const P = new Plan();
  const H = CONFIG.world.outpostSize / 2; // 32
  /** @type {any} */
  const info = { beacons: [], sentries: [], aa: [] };
  levelSite(P, cx, gy, cz, H, "minecraft:coarse_dirt", 24);
  // palisade with two gaps
  P.walls(cx - H, gy, cz - H, cx + H - 1, gy + 3, cz + H - 1, "minecraft:spruce_log");
  P.fill(cx - 3, gy, cz - H, cx + 2, gy + 3, cz - H, AIR);
  P.fill(cx - H, gy, cz - 3, cx - H, gy + 3, cz + 2, AIR);
  // beacon on blackstone pedestal
  P.fill(cx - 1, gy - 1, cz - 1, cx + 1, gy - 1, cz + 1, "minecraft:polished_blackstone");
  P.set(cx, gy, cz, "ww2:spawn_beacon");
  info.beacons.push({ x: cx, y: gy, z: cz });
  // flag
  P.set(cx + 5, gy, cz + 5, "minecraft:cobblestone_wall");
  P.set(cx + 5, gy + 1, cz + 5, "ww2:capture_flag");
  info.flag = { x: cx + 5, y: gy + 1, z: cz + 5 };
  // refinery hut
  const rx = cx - 18, rz = cz - 18;
  P.walls(rx - 4, gy, rz - 4, rx + 4, gy + 4, rz + 4, "minecraft:deepslate_bricks");
  P.fill(rx - 4, gy + 5, rz - 4, rx + 4, gy + 5, rz + 4, "minecraft:deepslate_brick_slab");
  P.fill(rx, gy, rz + 4, rx, gy + 2, rz + 4, AIR);
  P.set(rx, gy, rz, "ww2:refinery_core");
  P.set(rx + 2, gy + 3, rz + 2, "minecraft:lantern", { hanging: true });
  info.refinery = { x: rx, y: gy, z: rz };
  // armory tent with loot
  const ax = cx + 18, az = cz - 18;
  P.walls(ax - 3, gy, az - 3, ax + 3, gy + 2, az + 3, "minecraft:gray_wool");
  P.fill(ax - 3, gy + 3, az - 3, ax + 3, gy + 3, az + 3, "minecraft:gray_wool");
  P.fill(ax, gy, az + 3, ax, gy + 1, az + 3, AIR);
  chest(P, ax, gy, az - 2, [["ww2:rifle_round", 32], ["ww2:bolt_rifle", 1], ["ww2:grenade", 4],
    ["ww2:mg_belt", 1], ["minecraft:emerald", 4]]);
  // radar mast
  const mx = cx - 26, mz = cz;
  P.fill(mx, gy, mz, mx, gy + 6, mz, "minecraft:iron_bars");
  P.set(mx, gy + 7, mz, "ww2:radar");
  info.radar = { x: mx, y: gy + 7, z: mz };
  // sentries in sandbag nests
  for (const [dx, dz] of [[-26, -26], [26, -26], [26, 8]]) {
    P.walls(cx + dx - 2, gy, cz + dz - 2, cx + dx + 2, gy, cz + dz + 2, "ww2:sandbags");
    const pos = { x: cx + dx + 0.5, y: gy, z: cz + dz + 0.5 };
    info.sentries.push(pos);
    P.fn(cx + dx, gy, cz + dz, (dim) => spawnTurret(dim, "ww2:sentry", pos, "legion", rec.id));
  }
  const aaPos = { x: cx + 14.5, y: gy, z: cz + 0.5 };
  info.aa.push(aaPos);
  P.walls(cx + 12, gy, cz - 2, cx + 16, gy, cz + 2, "ww2:sandbags");
  P.fn(cx + 14, gy, cz, (dim) => spawnTurret(dim, "ww2:aa_gun", aaPos, "legion", rec.id));
  // airstrip along the south edge + hangar shed
  P.fill(cx - H + 1, gy - 1, cz + 22, cx + H - 2, gy - 1, cz + 28, "minecraft:gray_concrete");
  P.fill(cx - H + 1, gy, cz + 22, cx + H - 2, gy + 3, cz + 28, AIR);
  P.walls(cx - 30, gy, cz + 10, cx - 14, gy + 5, cz + 20, "minecraft:spruce_planks");
  P.fill(cx - 30, gy + 6, cz + 10, cx - 14, gy + 6, cz + 20, "minecraft:spruce_slab");
  P.fill(cx - 29, gy, cz + 20, cx - 15, gy + 4, cz + 20, AIR);
  const fPos = { x: cx - 26.5, y: gy, z: cz + 15.5 };
  const bPos = { x: cx - 18.5, y: gy, z: cz + 15.5 };
  P.fn(cx - 26, gy, cz + 15, (dim) => spawnPlane(dim, "ww2:fighter", fPos, "legion", rec.id, 90));
  P.fn(cx - 18, gy, cz + 15, (dim) => spawnPlane(dim, "ww2:bomber", bPos, "legion", rec.id, 90));
  P.fill(cx - 10, gy - 1, cz + 14, cx - 8, gy - 1, cz + 16, "ww2:refuel_pad");
  chest(P, cx - 6, gy, cz + 15, [["ww2:plane_fuel", 4], ["ww2:aircraft_bomb", 3]]);
  info.pad = { x: cx - 9, y: gy - 1, z: cz + 15 };
  // mine start + miners
  const sx = cx + 14, sz = cz + 12;
  P.fill(sx - 1, gy - 20, sz - 1, sx + 1, gy - 1, sz + 1, AIR);
  P.fill(sx, gy - 20, sz - 2, sx, gy - 1, sz - 2, "minecraft:cobblestone");
  P.fill(sx, gy - 20, sz - 1, sx, gy - 1, sz - 1, "minecraft:ladder", { facing_direction: 3 });
  P.walls(sx - 2, gy, sz - 2, sx + 2, gy, sz + 2, "minecraft:oak_fence");
  P.set(sx, gy, sz + 2, AIR);
  // garrison
  P.fn(cx, gy, cz, (dim) => {
    for (let i = 0; i < 3; i++) spawnLegion(dim, { x: cx + 4 + i, y: gy, z: cz - 6 }, "rifleman", { garrison: rec.id });
    spawnLegion(dim, { x: cx - 4, y: gy, z: cz - 6 }, "officer", { garrison: rec.id });
    for (let i = 0; i < 2; i++) spawnLegion(dim, { x: sx + 3, y: gy, z: sz + i }, "miner", { garrison: rec.id });
    for (const p of [...info.sentries, ...info.aa]) spawnLegion(dim, { x: p.x + 1.5, y: gy, z: p.z + 1.5 }, "gunner", { garrison: rec.id });
  });
  for (const [dx, dz] of [[-10, -10], [10, 10], [-10, 10], [10, -10]]) lamp(P, cx + dx, gy, cz + dz);
  return { plan: P, info };
}

// =============================================================================
// Grey Legion capital
// =============================================================================
export function capitalPlan(cx, gy, cz, rec) {
  const P = new Plan();
  const H = CONFIG.world.capitalSize / 2; // 64
  const WALL = "minecraft:deepslate_bricks";
  /** @type {any} */
  const info = { beacons: [], sentries: [], aa: [] };
  levelSite(P, cx, gy, cz, H, "minecraft:coarse_dirt", 30);
  for (const t of [0, 1, 2]) P.walls(cx - H + t, gy, cz - H + t, cx + H - 1 - t, gy + 9, cz + H - 1 - t, WALL);
  P.fill(cx - 4, gy, cz - H, cx + 3, gy + 5, cz - H + 2, AIR);
  // nuke facility (core = win target)
  P.walls(cx - 12, gy, cz - 12, cx + 11, gy + 10, cz + 11, "minecraft:polished_blackstone_bricks");
  P.fill(cx - 12, gy + 11, cz - 12, cx + 11, gy + 11, cz + 11, "minecraft:polished_blackstone_slab");
  P.fill(cx - 2, gy, cz + 11, cx + 1, gy + 4, cz + 11, AIR);
  P.fill(cx - 2, gy - 1, cz - 2, cx + 1, gy - 1, cz + 1, "minecraft:gold_block");
  P.fill(cx - 1, gy, cz - 1, cx, gy + 2, cz, "ww2:nuke_facility");
  info.core = { x: cx, y: gy + 1, z: cz };
  for (const [dx, dz] of [[-8, -8], [7, -8], [-8, 7], [7, 7]]) P.set(cx + dx, gy + 9, cz + dz, "minecraft:shroomlight");
  // capital refinery
  P.walls(cx - 40, gy, cz - 8, cx - 30, gy + 5, cz + 2, WALL);
  P.fill(cx - 35, gy, cz + 2, cx - 35, gy + 2, cz + 2, AIR);
  P.set(cx - 35, gy, cz - 3, "ww2:refinery_core");
  info.refinery = { x: cx - 35, y: gy, z: cz - 3 };
  // beacons
  for (const [dx, dz] of [[-42, -42], [42, -42], [-42, 30], [42, 30]]) {
    P.fill(cx + dx - 1, gy - 1, cz + dz - 1, cx + dx + 1, gy - 1, cz + dz + 1, "minecraft:polished_blackstone");
    P.set(cx + dx, gy, cz + dz, "ww2:spawn_beacon");
    info.beacons.push({ x: cx + dx, y: gy, z: cz + dz });
  }
  // radar
  P.fill(cx + 30, gy, cz - 30, cx + 30, gy + 10, cz - 30, "minecraft:iron_bars");
  P.set(cx + 30, gy + 11, cz - 30, "ww2:radar");
  info.radar = { x: cx + 30, y: gy + 11, z: cz - 30 };
  // turrets
  const sentryAt = [[-55, -55], [54, -55], [-55, 25], [54, 25], [-20, -40], [20, -40], [-20, 20], [20, 20]];
  for (const [dx, dz] of sentryAt) {
    const pos = { x: cx + dx + 0.5, y: gy, z: cz + dz + 0.5 };
    P.walls(cx + dx - 2, gy, cz + dz - 2, cx + dx + 2, gy, cz + dz + 2, "ww2:sandbags");
    info.sentries.push(pos);
    P.fn(cx + dx, gy, cz + dz, (dim) => spawnTurret(dim, "ww2:sentry", pos, "legion", rec.id));
  }
  for (const [dx, dz] of [[-30, -30], [30, 10], [-30, 10], [0, -30]]) {
    const pos = { x: cx + dx + 0.5, y: gy, z: cz + dz + 0.5 };
    P.walls(cx + dx - 3, gy, cz + dz - 3, cx + dx + 3, gy, cz + dz + 3, "ww2:sandbags");
    info.aa.push(pos);
    P.fn(cx + dx, gy, cz + dz, (dim) => spawnTurret(dim, "ww2:aa_gun", pos, "legion", rec.id));
  }
  // airfield (south)
  P.fill(cx - H + 3, gy - 1, cz + 40, cx + H - 4, gy - 1, cz + 50, "minecraft:gray_concrete");
  P.walls(cx - 58, gy, cz + 52, cx - 30, gy + 7, cz + 60, "minecraft:iron_block");
  P.fill(cx - 57, gy, cz + 52, cx - 31, gy + 6, cz + 52, AIR);
  for (let i = 0; i < 3; i++) {
    const pos = { x: cx - 52.5 + i * 8, y: gy, z: cz + 56.5 };
    P.fn(cx - 52 + i * 8, gy, cz + 56, (dim) => spawnPlane(dim, i === 0 ? "ww2:fighter" : "ww2:bomber", pos, "legion", rec.id, 90));
  }
  P.fn(cx, gy, cz, (dim) => {
    for (let i = 0; i < 6; i++) spawnLegion(dim, { x: cx - 5 + i * 2, y: gy, z: cz + 20 }, i % 3 === 0 ? "officer" : "rifleman", { garrison: rec.id });
    for (const p of [...info.sentries, ...info.aa]) spawnLegion(dim, { x: p.x + 1.5, y: gy, z: p.z + 1.5 }, "gunner", { garrison: rec.id });
  });
  for (let d = -48; d <= 48; d += 16) {
    lamp(P, cx + d, gy, cz - 20);
    lamp(P, cx + d, gy, cz + 30);
  }
  return { plan: P, info };
}
