"""Single source of truth for data-driven content (items, blocks, recipes).

Edit here, then run `python3 tools/gen_all.py` to regenerate pack JSON + textures.
"""

NS = "ww2"

# ---------------------------------------------------------------------------
# Items: id -> dict(name, stack, category, extra components, recipe)
# icon art lives in gen_textures.py under the same short id.
# ---------------------------------------------------------------------------
ITEMS = {
    # Weapons (hitscan, handled by scripts/combat/guns.js)
    "bolt_rifle": dict(name="Bolt-Action Rifle", stack=1, cat="equipment", hand=True),
    "pistol": dict(name="Pistol", stack=1, cat="equipment", hand=True),
    "semi_rifle": dict(name="Semi-Auto Rifle", stack=1, cat="equipment", hand=True),
    "scoped_ar": dict(name="Scoped Rifle (sneak to aim)", stack=1, cat="equipment", hand=True),
    "grenade": dict(name="Grenade", stack=16, cat="equipment",
                    extra={"minecraft:throwable": {"do_swing_animation": True, "launch_power_scale": 1.0,
                                                   "max_launch_power": 1.3},
                           "minecraft:projectile": {"projectile_entity": "ww2:grenade_projectile"}}),
    "satchel_charge": dict(name="Satchel Charge (place on target)", stack=8, cat="equipment",
                           extra={"minecraft:block_placer": {"block": "ww2:satchel_block"}}),
    # Ammo & supplies
    "rifle_round": dict(name="Rifle Rounds", stack=64, cat="items"),
    "mg_belt": dict(name="Machine-Gun Belt", stack=16, cat="items"),
    "aa_shell": dict(name="AA Shells", stack=16, cat="items"),
    "aircraft_bomb": dict(name="Aircraft Bomb", stack=8, cat="items"),
    "plane_fuel": dict(name="Plane Fuel", stack=16, cat="items"),
    # Uranium chain
    "raw_uranium": dict(name="Raw Uranium", stack=64, cat="items"),
    "uranium_dust": dict(name="Uranium Dust", stack=64, cat="items"),
    "enriched_uranium": dict(name="Enriched Uranium", stack=16, cat="items"),
    "bomb_core": dict(name="Bomb Core", stack=1, cat="items"),
    "bomb_casing": dict(name="Bomb Casing", stack=1, cat="items"),
    "nuke": dict(name="Atomic Bomb (load onto bomber, or place + redstone)", stack=1, cat="items",
                 extra={"minecraft:block_placer": {"block": "ww2:nuke_block"}}),
    # Hazmat suit (armor)
    "hazmat_helmet": dict(name="Hazmat Hood", stack=1, cat="equipment", armor=("slot.armor.head", 2)),
    "hazmat_chest": dict(name="Hazmat Suit", stack=1, cat="equipment", armor=("slot.armor.chest", 4)),
    "hazmat_legs": dict(name="Hazmat Trousers", stack=1, cat="equipment", armor=("slot.armor.legs", 3)),
    "hazmat_boots": dict(name="Hazmat Boots", stack=1, cat="equipment", armor=("slot.armor.feet", 1)),
    # Soldiers & stations
    "recruitment_papers": dict(name="Recruitment Papers (use on villager)", stack=16, cat="items"),
    "whistle": dict(name="Whistle (orders)", stack=1, cat="equipment"),
    "sentry_kit": dict(name="Sentry MG Kit (place)", stack=4, cat="equipment"),
    "aa_kit": dict(name="AA Gun Kit (place)", stack=4, cat="equipment"),
    "debug_tool": dict(name="WW2 Debug Menu (operators)", stack=1, cat="none"),
}

# ---------------------------------------------------------------------------
# Blocks
#   tex: texture short name, or dict of face -> short name
#   comp: our script component (ww2:machine etc.)
# ---------------------------------------------------------------------------
BLOCKS = {
    "uranium_ore": dict(name="Uranium Ore", tex="ww2_uranium_ore", mine=3.0, blast=3, light=3, loot_empty=True),
    "deepslate_uranium_ore": dict(name="Deepslate Uranium Ore", tex="ww2_deepslate_uranium_ore", mine=4.5, blast=3,
                                  light=3, loot_empty=True),
    # Immune to explosions; script enforces diamond+ pickaxe. JSON mining time = CONFIG.beacon.miningSeconds
    "spawn_beacon": dict(name="Obsidian Spawn Beacon", tex={"*": "ww2_beacon_side", "up": "ww2_beacon_top"},
                         mine=30.0, blast=None, light=10, loot_empty=True, comp="ww2:beacon",
                         tick=[400, 800]),
    "crusher": dict(name="Crusher", tex={"*": "ww2_machine_side", "up": "ww2_crusher_top", "north": "ww2_crusher_front"},
                    mine=3.0, blast=20, comp="ww2:machine"),
    "centrifuge": dict(name="Centrifuge", tex={"*": "ww2_machine_side", "up": "ww2_centrifuge_top",
                                               "north": "ww2_centrifuge_front"}, mine=3.0, blast=20,
                       comp="ww2:machine", light=4),
    "fuel_still": dict(name="Fuel Still", tex={"*": "ww2_machine_side", "up": "ww2_still_top", "north": "ww2_still_front"},
                       mine=3.0, blast=20, comp="ww2:machine"),
    "bomb_bay": dict(name="Bomb Assembly Bay", tex={"*": "ww2_machine_side", "up": "ww2_bombbay_top",
                                                    "north": "ww2_bombbay_front"}, mine=5.0, blast=40,
                     comp="ww2:machine"),
    "refinery_core": dict(name="Legion Refinery Core", tex={"*": "ww2_refinery_side", "up": "ww2_refinery_top"},
                          mine=60.0, blast=1200, comp="ww2:machine", light=6, loot_empty=True),
    "radar": dict(name="Radar Station", tex={"*": "ww2_radar_side", "up": "ww2_radar_top"}, mine=4.0, blast=1200,
                  comp="ww2:machine", light=5),
    "capture_flag": dict(name="Outpost Flag", tex={"*": "ww2_flag_legion"}, mine=60.0, blast=1200,
                         comp="ww2:machine", loot_empty=True,
                         states={"ww2:captured": [False, True]},
                         perm_tex={"q.block_state('ww2:captured')": {"*": "ww2_flag_allied"}}),
    "weapon_rack": dict(name="Weapon Rack", tex={"*": "ww2_rack_side", "north": "ww2_rack_full"}, mine=2.0, blast=6,
                        loot_empty=True),
    "weapon_rack_empty": dict(name="Weapon Rack (empty)", tex={"*": "ww2_rack_side", "north": "ww2_rack_empty"},
                              mine=2.0, blast=6),
    "war_room_console": dict(name="War Room Console", tex={"*": "ww2_machine_side", "up": "ww2_console_top",
                                                           "north": "ww2_console_front"}, mine=4.0, blast=1200,
                             comp="ww2:machine", light=7),
    "hangar_console": dict(name="Hangar Console", tex={"*": "ww2_machine_side", "up": "ww2_console_top",
                                                       "north": "ww2_hangar_front"}, mine=4.0, blast=1200,
                           comp="ww2:machine", light=7),
    "refuel_pad": dict(name="Refuel / Rearm Pad", tex={"*": "ww2_pad_side", "up": "ww2_pad_top"}, mine=3.0, blast=30),
    "satchel_block": dict(name="Armed Satchel Charge", tex={"*": "ww2_satchel"}, mine=0.5, blast=0, comp="ww2:satchel",
                          loot_empty=True, small=True),
    # Placed atomic bomb: detonates when powered by redstone; mining it returns the bomb item.
    "nuke_block": dict(name="Atomic Bomb (placed)", tex={"*": "ww2_nuke_block_side", "up": "ww2_nuke_block_top",
                                                          "down": "ww2_nuke_block_top"},
                       mine=2.0, blast=None, light=3, comp="ww2:nuke_block", tick=[10, 10],
                       loot="loot_tables/ww2/nuke_block.json",
                       # redstone_consumer needs block format >= 1.26.0 (earlier formats need the
                       # "Upcoming Creator Features" experiment, otherwise the whole block fails to load)
                       fmt="1.26.0",
                       extra={"minecraft:redstone_consumer": {"min_power": 1, "propagates_power": False}}),
    "nuke_facility": dict(name="Legion Nuke Facility Core", tex={"*": "ww2_nukefac_side", "up": "ww2_nukefac_top"},
                          mine=-1, blast=None, light=12, loot_empty=True, comp="ww2:machine"),
    "sandbags": dict(name="Sandbags", tex={"*": "ww2_sandbags"}, mine=1.0, blast=18),
}

# ---------------------------------------------------------------------------
# Recipes (crafting table unless noted). key letters map to item ids.
# ---------------------------------------------------------------------------
RECIPES = [
    # Tier 1 (iron)
    dict(id="bolt_rifle", pattern=["  I", " IW", "IW "], key={"I": "minecraft:iron_ingot", "W": "#minecraft:planks"},
         out="ww2:bolt_rifle"),
    dict(id="pistol", pattern=["II", " W"], key={"I": "minecraft:iron_ingot", "W": "#minecraft:planks"},
         out="ww2:pistol"),
    dict(id="grenade", pattern=[" I ", "IGI", " I "], key={"I": "minecraft:iron_nugget", "G": "minecraft:gunpowder"},
         out="ww2:grenade", count=2),
    # Tier 2
    dict(id="semi_rifle", pattern=[" RI", "IGI", "WI "],
         key={"I": "minecraft:iron_ingot", "R": "minecraft:redstone", "G": "minecraft:gunpowder",
              "W": "#minecraft:planks"}, out="ww2:semi_rifle"),
    dict(id="satchel_charge", shapeless=["minecraft:tnt", "minecraft:string", "minecraft:leather"],
         out="ww2:satchel_charge"),
    # Tier 3
    dict(id="scoped_ar", pattern=["GDR", "DID", "D  "],
         key={"G": "minecraft:glass", "D": "minecraft:diamond", "R": "minecraft:redstone", "I": "minecraft:iron_ingot"},
         out="ww2:scoped_ar"),
    dict(id="hazmat_helmet", pattern=["LIL", "LGL"],
         key={"L": "minecraft:leather", "I": "minecraft:iron_ingot", "G": "minecraft:glass_pane"},
         out="ww2:hazmat_helmet"),
    dict(id="hazmat_chest", pattern=["L L", "LIL", "LLL"], key={"L": "minecraft:leather", "I": "minecraft:iron_ingot"},
         out="ww2:hazmat_chest"),
    dict(id="hazmat_legs", pattern=["LIL", "L L", "L L"], key={"L": "minecraft:leather", "I": "minecraft:iron_ingot"},
         out="ww2:hazmat_legs"),
    dict(id="hazmat_boots", pattern=["L L", "I I"], key={"L": "minecraft:leather", "I": "minecraft:iron_ingot"},
         out="ww2:hazmat_boots"),
    # Ammo
    dict(id="rifle_rounds", shapeless=["minecraft:copper_ingot", "minecraft:gunpowder"], out="ww2:rifle_round",
         count=16),
    dict(id="mg_belt", pattern=["CCC", "GGG", "CCC"], key={"C": "minecraft:copper_ingot", "G": "minecraft:gunpowder"},
         out="ww2:mg_belt"),
    dict(id="aa_shell", pattern=[" I ", "IGI", "IGI"], key={"I": "minecraft:iron_ingot", "G": "minecraft:gunpowder"},
         out="ww2:aa_shell", count=2),
    dict(id="aircraft_bomb", shapeless=["minecraft:tnt", "minecraft:iron_ingot", "minecraft:iron_ingot"],
         out="ww2:aircraft_bomb"),
    # Nuke parts
    dict(id="bomb_core", pattern=["EEE", "EBE", "EEE"],
         key={"E": "ww2:enriched_uranium", "B": "minecraft:iron_block"}, out="ww2:bomb_core"),
    dict(id="bomb_casing", pattern=["ITI", "TRT", "ITI"],
         key={"I": "minecraft:iron_block", "T": "minecraft:tnt", "R": "minecraft:redstone_block"},
         out="ww2:bomb_casing"),
    # Soldiers & stations
    dict(id="recruitment_papers", shapeless=["minecraft:paper", "minecraft:paper", "minecraft:ink_sac",
                                             "minecraft:emerald"], out="ww2:recruitment_papers", count=2),
    dict(id="whistle", pattern=["I I", " I "], key={"I": "minecraft:iron_nugget"}, out="ww2:whistle"),
    dict(id="sentry_kit", pattern=["III", "RBR", "I I"],
         key={"I": "minecraft:iron_ingot", "R": "minecraft:redstone", "B": "ww2:mg_belt"}, out="ww2:sentry_kit"),
    dict(id="aa_kit", pattern=["I I", "IRI", "BBB"],
         key={"I": "minecraft:iron_block", "R": "minecraft:redstone", "B": "minecraft:iron_ingot"},
         out="ww2:aa_kit"),
    # Machines & blocks (rebuildable)
    dict(id="crusher", pattern=["III", "PRP", "SSS"],
         key={"I": "minecraft:iron_ingot", "P": "minecraft:piston", "R": "minecraft:redstone", "S": "minecraft:stone"},
         out="ww2:crusher"),
    dict(id="centrifuge", pattern=["IRI", "RDR", "IRI"],
         key={"I": "minecraft:iron_block", "R": "minecraft:redstone", "D": "minecraft:diamond"}, out="ww2:centrifuge"),
    dict(id="fuel_still", pattern=["I I", "IBI", "FFF"],
         key={"I": "minecraft:iron_ingot", "B": "minecraft:bucket", "F": "minecraft:furnace"}, out="ww2:fuel_still"),
    dict(id="bomb_bay", pattern=["III", "R R", "III"], key={"I": "minecraft:iron_block", "R": "minecraft:redstone_block"},
         out="ww2:bomb_bay"),
    dict(id="radar", pattern=[" I ", "IRI", "BCB"],
         key={"I": "minecraft:iron_ingot", "R": "minecraft:redstone_block", "B": "minecraft:iron_block",
              "C": "minecraft:compass"}, out="ww2:radar"),
    dict(id="sandbags", pattern=["SS", "SS"], key={"S": "minecraft:sand"}, out="ww2:sandbags", count=4),
    dict(id="refuel_pad", pattern=["YBY"], key={"Y": "minecraft:yellow_concrete", "B": "minecraft:iron_block"},
         out="ww2:refuel_pad"),
]
