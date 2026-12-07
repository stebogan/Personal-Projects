# WW2 Simulator: Minecraft Bedrock Realms add-on

A co-op war sim. You and your recruited villager soldiers defend a 200×200 walled compound
against **the Grey Legion**, a fictional Axis-style faction. Both sides race to refine
uranium into an atomic bomb. You win by flying a bomber to the Legion capital and destroying it
before their nuke bomber reaches you.

> The enemy uses a fictional name and insignia (a grey/red chevron). No real-world symbols are used.
> Rename the faction in one place: `CONFIG.faction` in `packs/WW2_BP/scripts/config.js`.

---

## Install

**Requirements:** Minecraft Bedrock **1.26.10 or newer** (Script API `@minecraft/server` 2.6.0 and
`@minecraft/server-ui` 2.0.0, both stable).
**No experimental toggles are needed.** The add-on uses only stable APIs, and *Beta APIs* can stay off.

1. Build the add-on file (or use a prebuilt `dist/WW2_Simulator.mcaddon`):
   ```bash
   python3 tools/package.py         # -> dist/WW2_Simulator.mcaddon
   ```
2. Open `WW2_Simulator.mcaddon` on a device with Minecraft. It imports both packs.
3. **Realm, option A (new Realm world):** create a local world with **WW2 Simulator (Behavior)**
   and **WW2 Simulator (Resources)** active, then go to *Realm settings → Replace World* and upload it.
4. **Realm, option B (existing Realm):** *Edit Realm → Add-Ons / Behavior Packs* and activate
   **WW2 Simulator (Behavior)**. The resource pack is added automatically as a dependency.
5. Join the Realm. When the first player is online, the compound builds at world origin,
   spread over ticks. It takes about a minute, and players are teleported inside when it finishes.

Use a fresh world if you can. Uranium ore only generates in newly generated chunks.

---

## How to play

| Goal | How |
|---|---|
| Gear up | You start with nothing. Craft tools as normal. The **Armory** (north-east) has 3 bolt-action rifles, ammo, recruitment papers and whistles. Empty racks there show the tier 2 and 3 recipes. |
| Shoot | Hold a gun and press **use** (right-click or tap). Rounds come from your inventory (copper ingot + gunpowder = 16 rounds). Scoped rifle: **sneak** to zoom. |
| Recruit | Use **Recruitment Papers** on a villager, pay 5 emeralds, and pick Rifleman, Gunner or Medic. |
| Orders | Use the **Whistle** to cycle *Follow → Hold → Man the guns* (Gunners only for the last one). Look at one soldier to order just that soldier. |
| Turrets | Ride a sentry or AA gun. Aim with your view and **attack** (left-click / tap) to fire a burst. Don't press JUMP: Bedrock dismounts you. Interact with MG belts or AA shells to reload, or with an iron ingot to repair. Craft kits to place new ones. |
| Uranium | Mine **uranium ore** (diamond depth) with an iron pickaxe or better. Raw uranium → **Crusher** → dust → **Centrifuge** (+coal) → enriched uranium. The centrifuge is loud, so raids get bigger while it runs. |
| The bomb | 8 enriched uranium + iron block = **Bomb Core**. Iron blocks + TNT + redstone block = **Bomb Casing**. Assemble both in the **Bomb Bay**, then use the bomb on the **bomber** to load it. Or **place** the bomb like a block and power it with redstone (lever, button, pressure plate, a timer circuit...) to detonate it on the spot. Mining a placed bomb gives it back. |
| Fly | Ride a plane. **W/S** = throttle, **look** = steer, **attack** (left-click / tap) = gun burst (fighter) or drop a bomb (bomber, airborne only; attack twice to release the atomic bomb), **sneak** = bail out with a parachute. Don't press JUMP: Bedrock dismounts riders who jump. Reach takeoff speed on the runway and look up to lift off. To land: get below about 100 km/h and descend gently. Under 15 blocks a LANDING line on the HUD shows whether your speed and descent are OK, and below 6 blocks the plane softens a moderate descent for you. A firm touchdown is a *hard landing* that damages the plane; only a fast or steep one is a crash. Let go of W after touchdown and the plane rolls to a stop. Refuel and rearm on the yellow **refuel pad**, which pulls from nearby chests, or use fuel/bombs/belts on the plane directly. |
| Outposts | Mine each obsidian **spawn beacon** with a diamond pickaxe (about 30 s, and it raises the alarm), or nuke it. Then clear the area and stand at the flag for 60 s to **capture** it. Captured outposts become forward bases: their radar joins your network, their refinery speeds up your centrifuge, and you can use the flag as a respawn point. You can also **blow up** an outpost refinery with satchel charges or bombs (−5% enemy progress). |
| War Room | The 64×64 map table in the HQ shows terrain and live icons inside radar coverage. Use the **War Room Console** to pan, zoom, read the situation report and see the activity log. |
| Radiation | Carrying uranium (and standing in fallout) causes hunger, then weakness, then wither. A full **hazmat suit** blocks it. |
| Win / lose | Nuke the Legion capital's core to win. If the Legion bomb reaches 100%, their nuke bomber launches with an escort. Shoot it down and their progress drops to 60%. If it reaches the compound, you lose. |

---

## Debug commands (operators)

`/ww2:debug <action> [value]`. The same actions work via `/scriptevent ww2:debug <action> [value]`
and through the **WW2 Debug Menu** item (`/give @s ww2:debug_tool`, or `/ww2:debug menu`).

| Action | Effect |
|---|---|
| `menu` | Open the debug form |
| `status` | Campaign state, stats, save size |
| `reveal` | Reveal the map and discover every base |
| `nuke_progress <0-100>` | Set enemy bomb progress (100 launches the nuke bomber) |
| `raid [size]` | Spawn a raiding party about 110 blocks away, heading for you |
| `air_raid [patrol]` | Enemy bombing run (or patrol) inbound |
| `kit <1-4>` | Tier 1 / 2 / 3 gear, 4 = bomb parts + nuke |
| `tp [index]` | Teleport above a base (no value lists the indexes) |
| `verbose` | Toggle verbose logging (content log + chat for you) |
| `rebuild_compound` | Repair the compound: re-runs terrain and buildings (keeps campaign state, no duplicate turrets or chest refills) |
| `rebuild_bases` | Repair every Legion base that was already built, the next time a player comes near it (doesn't bring back destroyed beacons or refineries) |
| `reset_campaign` | New campaign: progress, stats and outpost ownership reset, beacons restored |
| `win` | Force victory (testing) |

---

## Balancing

Every tunable number lives in **`packs/WW2_BP/scripts/config.js`**. That covers outpost count and
distances, raid escalation, soldier caps, weapon damage and fire rates, centrifuge time, enemy
progress rates, radar radius, map scale, plane fuel, blast radius and more. A few values must also
live in JSON and are marked `JSON:` in the config. The main one is the beacon mining time
(`blocks/spawn_beacon.json`).

---

## Project layout

```
WW2_Simulator/
  packs/WW2_BP/              behavior pack
    scripts/
      main.js                entry point
      config.js              all tunables
      core/                  versioned save system, HUD, activity log, helpers
      world/                 tiled procedural builder, blueprints, campaign setup
      combat/                hitscan guns, grenades, satchels, bombs
      legion/                Grey Legion units and spawn beacons
      soldiers/  stations/   recruitment & orders, sentry/AA turrets
      refinery/              crusher, centrifuge, still, bomb bay, enemy progress, capture
      strategic/             off-screen raid / aircraft simulation
      warroom/               radar network, live map table, console
      aircraft/              flight model, AI pilots, refuel/rearm, hangar rebuilds
      endgame/               staged nuke, radiation/fallout, win/lose/reset
      debug/                 /ww2:debug and the debug menu
  packs/WW2_RP/              resource pack (generated textures, models, text)
  tools/                     generators, validators, smoke test, packager
```

Items, blocks, recipes, entities, textures and lang are **generated** from `tools/content.py`,
`tools/gen_textures.py` and `tools/gen_entities.py`. Edit those, then run `python3 tools/gen_all.py`.
All art is deliberately simple placeholder pixel art. Any PNG can be replaced in place.

### Developer checks

```bash
npm install            # Script API typings + TypeScript (dev only)
npm run check          # type-check every script against the official 2.6.0 typings (strict null checks)
npm run validate       # JSON parses; every minecraft:/ww2: id, effect, texture and geometry exists
# stricter: also check sounds/particles and that every component is supported by the file's
# format_version without experiments (needs checkouts of Mojang/bedrock-samples and
# MicrosoftDocs/minecraft-creator):
python3 tools/validate.py --samples ../bedrock-samples --docs ../minecraft-creator
npm run smoke          # runs the real scripts in Node against a stubbed Minecraft API
npm run package        # dist/WW2_Simulator.mcaddon
```

The smoke test builds the compound, an outpost and the capital, then runs about two in-game days
of raids and air raids. It launches the enemy nuke and detonates a player nuke on the capital. It
fails on runaway entity spawning or if the win condition doesn't trigger.

---

## Implementation notes (decisions made while building)

- **Stable APIs only.** The `min_engine_version` is 1.26.10 so any current Realm works. No beta
  modules are used.
- **Structures are built procedurally by script**, not from `.mcstructure` files. Each base is a
  list of block operations run in 48×48 tiles, a few per tick. A temporary ticking area loads each
  tile first, which avoids the 64×64 structure limit entirely. Builds are idempotent, so a server
  restart mid-build simply re-runs.
- **Outposts and the capital are built lazily**, the first time a player comes within about 150 blocks.
  Until then they exist only as strategic records: they still feed enemy progress, launch raids and
  show on the map once discovered.
- **Strategic layer:** raids and enemy planes are records that move every 20 ticks. A raid becomes
  real mobs when a player is near it or near its objective, and turns back into a record when
  everyone leaves. Out of sight, materialized raiders advance by short teleport hops toward their
  objective. An unattended base auto-resolves the fight (walls, turrets, garrison), and any losses
  are applied to real turrets the next time the compound is loaded.
- **Map table:** terrain is sampled near players, plus a slow background radar sweep that loads one
  chunk at a time inside coverage (`CONFIG.radar.survey`). Bright concrete means live radar
  coverage, terracotta means seen earlier, and black means unknown. Markers are flat icon entities
  teleported over the table every 10 ticks.
- **Vanilla pillagers and ravagers are removed on spawn.** Vanilla pillager-outpost *structures* can't
  be reliably disabled from an add-on, so they may still generate as empty ruins.
- **Scope zoom** uses the stable `camera.setFov` and is reset with `camera fov_clear`.
- **Turret and plane triggers use attack (left-click / tap)**, not the use button or JUMP. Bedrock
  dismounts a rider who presses JUMP on a vehicle, so JUMP can't be a trigger. Each click fires a short burst.

## Known limitations / not yet verified in-game

- **Not yet tested in a running Minecraft client or Realm.** Everything is verified statically
  (official typings, Microsoft's `mct validate`, a vanilla-id validator) and with a Node smoke test
  against a stubbed API. Expect a tuning pass in-game. The most likely items:
  - flight feel (`CONFIG.aircraft`)
  - rider seat offsets
  - map-marker icon orientation
  - how eagerly gunner soldiers use `find_mount` to reach turrets
  - texture alignment on the custom models
- **Downed/revive state (§12) is not implemented.** The stable API can cancel lethal damage, but it
  can't force players into a crawling pose or give a reliable revive interaction on another player.
  Players respawn at HQ, or at a captured outpost flag they set as their respawn point.
- Turret and plane models only turn left and right; the barrels don't tilt with pitch.
- Allied planes appear on the map only while someone is flying them.
- The atomic bomb blast clears block columns outward from the impact over about 5 seconds: a cylinder of radius 40
  rising 64 blocks (trees, hills and aircraft included) over a 20-block-deep bowl crater (`CONFIG.nuke`).
  The blast area is force-loaded first, so the whole crater forms even if nobody is nearby. Fallout lasts 3 in-game days.
