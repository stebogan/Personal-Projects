// =============================================================================
// WW2 Simulator - every tunable number lives here.
// Change values, reload the world (or /reload), and the scripts pick them up.
// Values that must also live in JSON (block mining time, entity health) are
// marked "JSON:" with the file to edit.
// =============================================================================

export const CONFIG = {
  // --- Faction naming (rename the enemy in one place) -----------------------
  faction: {
    enemyName: "the Grey Legion",
    enemyShort: "Legion",
    alliedName: "Allied Command",
  },

  // --- Save data ---------------------------------------------------------------
  save: {
    // Autosave the in-memory state to world dynamic properties every N ticks.
    autosaveTicks: 200,
  },

  // --- World layout (§4) ------------------------------------------------------
  world: {
    compoundSize: 200, // square, centered on origin
    compoundWallHeight: 6,
    // Blocks per job step while building structures (lower = less lag, slower build).
    buildOpsPerTick: 24,
    outpostCount: 8,
    outpostMinDist: 300,
    outpostMaxDist: 1200,
    outpostSize: 64,
    capitalMinDist: 1800,
    capitalMaxDist: 2500,
    capitalSize: 128,
    // Outposts/capital are physically built when a player first comes this close
    // (their chunks have to be loaded to place blocks).
    lazyBuildDistance: 112,
    suppressVanillaPillagers: true,
  },

  // --- Uranium (§8.1). JSON: features/ww2_uranium_*.json, feature_rules/*.json --
  uranium: {
    // Radiation weight per item while carried (§12)
    radiation: {
      "ww2:raw_uranium": 1,
      "ww2:uranium_dust": 1,
      "ww2:enriched_uranium": 3,
      "ww2:bomb_core": 12,
      "ww2:nuke": 12,
    },
  },

  // --- Spawn beacons (§5) ------------------------------------------------------
  beacon: {
    // JSON: blocks/spawn_beacon.json "seconds_to_destroy" (default 30)
    miningSeconds: 30,
    alarmRadius: 32,
    garrisonRadius: 40,
    garrisonCap: 6, // live legion units near a beacon before it stops topping up
    garrisonSpawnCount: 2,
    // Beacon tick interval is in JSON (minecraft:tick interval_range): 400-800 ticks
  },

  // --- Weapons (§6) -------------------------------------------------------------
  // damage in half-hearts, cooldownTicks = minimum ticks between shots
  weapons: {
    "ww2:bolt_rifle": { damage: 14, range: 96, cooldownTicks: 26, ammo: "ww2:rifle_round", spread: 0.002, sound: "firework.blast", category: "ww2_bolt" },
    "ww2:pistol": { damage: 6, range: 32, cooldownTicks: 8, ammo: "ww2:rifle_round", spread: 0.02, sound: "firework.blast", category: "ww2_pistol" },
    "ww2:semi_rifle": { damage: 9, range: 72, cooldownTicks: 7, ammo: "ww2:rifle_round", spread: 0.01, sound: "firework.blast", category: "ww2_semi" },
    "ww2:scoped_ar": { damage: 10, range: 128, cooldownTicks: 6, ammo: "ww2:rifle_round", spread: 0.004, sound: "firework.blast", category: "ww2_ar", scopeFov: 30 },
  },
  grenade: { fuseTicks: 50, power: 2.5, throwSpeed: 1.3 },
  satchel: { fuseTicks: 100, power: 3.5, structureRadius: 4 },
  explosionsBreakBlocks: true,

  // --- Grey Legion & raids (§3, §9) ---------------------------------------------
  raids: {
    baseRaidsPerDay: 1,
    escalationPerDay: 0.15, // +15% raid frequency/size per in-game day
    baseSize: 3,
    sizePerOnlinePlayer: 2,
    maxSize: 18,
    centrifugeMultiplier: 1.5,
    speedBlocksPerStep: 3, // abstract movement per sim step (20 ticks)
    counterattackChancePerDay: 0.5, // chance per day a captured outpost is counterattacked
    officerChance: 0.2,
  },

  // --- Soldiers (§7) --------------------------------------------------------------
  soldiers: {
    recruitCostEmeralds: 5,
    capPerPlayer: 8,
    capPerRealm: 24,
    medicHealRadius: 8,
    medicHealAmount: 4,
    medicIntervalTicks: 100,
  },

  // --- Turrets (§7.3) ---------------------------------------------------------------
  turrets: {
    sentry: { damage: 5, range: 48, cooldownTicks: 3, startAmmo: 400, ammoItem: "ww2:mg_belt", ammoPerItem: 100 },
    aa: { damage: 12, range: 112, cooldownTicks: 8, startAmmo: 120, ammoItem: "ww2:aa_shell", ammoPerItem: 20 },
    aiScanTicks: 10,
    rebuildCost: { "minecraft:iron_ingot": 12, "minecraft:redstone": 4 },
  },

  // --- Refining & nuke race (§8) ------------------------------------------------------
  refinery: {
    crusherTicks: 60,
    // A full core = coreEnrichedNeeded enriched uranium. Total time for a full
    // core is centrifugeDaysPerCore in-game days at base speed.
    coreEnrichedNeeded: 8,
    centrifugeDaysPerCore: 3,
    centrifugeFuelPerUnit: 4, // coal/charcoal per enriched uranium
    capturedRefineryBoost: 0.25, // +25% enrichment speed per captured outpost
    stillTicks: 100, // fuel still: ticks per Plane Fuel
  },
  enemyNuke: {
    perRefineryPerDay: 1.0, // % per in-game day per active outpost refinery
    capitalPerDay: 3.0,
    destroyPenalty: 5.0,
    milestones: [25, 50, 75, 90],
    afterShotDown: 60,
    startProgress: 0,
  },
  capture: {
    holdSeconds: 60,
    radius: 40,
    flagRadius: 4,
  },

  // --- Strategic layer (§9) -------------------------------------------------------------
  strategic: {
    stepTicks: 20,
    materializeDistance: 96,
    dematerializeDistance: 128,
    maxLiveRaidEntities: 40,
    maxRecords: 40,
  },

  // --- Radar & War Room map (§10) ---------------------------------------------------------
  radar: {
    radius: 400,
    // Background survey: briefly loads one chunk at a time inside radar coverage
    // to sample terrain for the map. Set enabled:false on very weak servers.
    survey: { enabled: true, intervalTicks: 200 },
    rebuildCost: { "minecraft:iron_block": 4, "minecraft:redstone": 16 },
  },
  map: {
    tableSize: 64, // blocks per side
    blocksPerCell: 32, // finest zoom
    zoomLevels: [32, 96], // blocks per table block for each zoom level
    cacheExtent: 3072, // terrain cache covers -extent..+extent on X and Z
    markerTicks: 10,
    terrainBlocksPerTick: 48,
    maxMarkers: 64,
    surveyPerPlayerTicks: 40,
    logLength: 30,
  },

  // --- Aircraft (§11) ------------------------------------------------------------------
  aircraft: {
    fuelSeconds: 180,
    fighterAmmo: 300,
    bomberBombs: 6,
    takeoffSpeed: 0.9, // blocks/tick
    maxSpeed: { fighter: 2.2, bomber: 1.6 },
    accel: 0.03,
    stallSpeed: 0.7,
    // Landing: touch down at or below safeLandingSpeed with a sink rate at or
    // below maxSinkRate (blocks/tick). Up to hardLandingFactor x those limits is
    // a hard landing (plane damaged by hardLandingDamage of its max health);
    // beyond that the plane crashes. Below landingAssistHeight the sink rate is
    // limited automatically when you are slow enough.
    safeLandingSpeed: 1.4,
    maxSinkRate: 0.45,
    hardLandingFactor: 1.6,
    hardLandingDamage: 0.3,
    landingAssistHeight: 6,
    groundFriction: 0.02,
    turnRateDeg: 4, // max yaw/pitch change per tick
    gunDamage: 5,
    gunRange: 80,
    gunCooldownTicks: 3,
    bombPower: 4,
    health: { fighter: 60, bomber: 100 },
    rebuildTicks: 2400,
    rebuildCost: {
      fighter: { "minecraft:iron_block": 6, "minecraft:redstone": 8, "ww2:plane_fuel": 2 },
      bomber: { "minecraft:iron_block": 10, "minecraft:redstone": 12, "ww2:plane_fuel": 4 },
    },
    parachuteSeconds: 30,
    enemyPatrolsPerDay: 2,
    enemyBombingRunsPerDay: 1,
    enemyPlaneSpeedPerStep: 30, // abstract blocks per 20 ticks
  },

  // --- Hazards (§12) ------------------------------------------------------------------------
  radiation: {
    checkTicks: 40,
    hungerAt: 1,
    weaknessAt: 6,
    witherAt: 16,
    falloutDamage: 2,
  },

  // --- Nukes & endgame (§13) ---------------------------------------------------------------
  nuke: {
    blastRadius: 40,
    falloutDays: 3,
    falloutRadiusMultiplier: 1.6,
    // Blast shape: a cylinder of blastRadius rising blastHeight blocks above
    // the impact (trees, hills, buildings, aircraft are all inside it), over a
    // bowl-shaped crater craterDepth deep.
    blastHeight: 64,
    craterDepth: 20,
    columnsPerTick: 60, // block columns cleared per tick (~4 s for radius 40)
    nukeBomberSpeedPerStep: 24,
    nukeBomberHealth: 200,
    escortCount: 2,
  },

  // --- HUD -------------------------------------------------------------------------------
  hud: {
    refreshTicks: 10,
  },

  debug: {
    verbose: false,
  },
};

// One in-game day in ticks.
export const DAY_TICKS = 24000;
