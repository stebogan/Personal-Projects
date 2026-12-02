"""Generate entity behavior/client JSON, geometry, render controllers, animations, attachables."""
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..", "packs")
BP = os.path.join(ROOT, "WW2_BP")
RP = os.path.join(ROOT, "WW2_RP")
EFMT = "1.21.90"


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def fam(value, subject="other", op="=="):
    return {"test": "is_family", "subject": subject, "operator": op, "value": value}


def same_faction_immunity(family):
    """Bullets/explosions from your own side do no damage."""
    return {"minecraft:damage_sensor": {"triggers": [
        {"on_damage": {"filters": fam(family)}, "deals_damage": "no"},
        {"cause": "fall", "deals_damage": "yes", "damage_multiplier": 0.5},
    ]}}


def base_mob(families, health, speed=0.33):
    return {
        "minecraft:type_family": {"family": families},
        "minecraft:health": {"value": health, "max": health},
        "minecraft:collision_box": {"width": 0.6, "height": 1.9},
        "minecraft:movement": {"value": speed},
        "minecraft:movement.basic": {},
        "minecraft:jump.static": {},
        "minecraft:navigation.walk": {"can_path_over_water": True, "avoid_water": True, "can_open_doors": True,
                                      "avoid_damage_blocks": True},
        "minecraft:can_climb": {},
        "minecraft:physics": {},
        "minecraft:pushable": {"is_pushable": True, "is_pushable_by_piston": True},
        "minecraft:breathable": {"total_supply": 15, "suffocate_time": 0},
        "minecraft:nameable": {},
        "minecraft:persistent": {},
        "minecraft:follow_range": {"value": 48, "max": 48},
        "minecraft:behavior.float": {"priority": 0},
        "minecraft:behavior.look_at_player": {"priority": 8, "look_distance": 8},
        "minecraft:behavior.random_look_around": {"priority": 9},
        "minecraft:shooter": {"def": "ww2:bullet"},
        "minecraft:conditional_bandwidth_optimization": {},
    }


def ranged(radius=22, imin=1.6, imax=3.0, priority=3):
    return {"minecraft:behavior.ranged_attack": {"priority": priority, "attack_interval_min": imin,
                                                 "attack_interval_max": imax, "attack_radius": radius}}


def targets(families, radius=28, priority=2):
    return {"minecraft:behavior.nearest_attackable_target": {
        "priority": priority, "must_see": True, "reselect_targets": True, "within_radius": radius,
        "entity_types": [{"filters": {"any_of": [fam(f) for f in families]}, "max_dist": radius}]}}


def role_events(prefix, roles):
    """One event per role: swap component groups and set the int role property."""
    events = {}
    for i, r in enumerate(roles):
        events[f"ww2:as_{r}"] = {
            "remove": {"component_groups": [f"ww2:{x}" for x in roles if x != r]},
            "add": {"component_groups": [f"ww2:{r}"]},
            "set_property": {f"ww2:role": i},
        }
    return events


# ---------------------------------------------------------------------------
# Grey Legion (one entity, four roles)
# ---------------------------------------------------------------------------
def legion():
    roles = ["rifleman", "officer", "gunner", "miner"]
    hostile_to = ["player", "ww2_ally", "irongolem"]
    comps = base_mob(["ww2_legion", "monster", "mob"], 20, 0.32)
    comps.update(same_faction_immunity("ww2_legion"))
    comps.update({
        "minecraft:behavior.hurt_by_target": {"priority": 1, "entity_types": {
            "filters": fam("ww2_legion", op="!="), "max_dist": 48}},
        "minecraft:loot": {"table": "loot_tables/ww2/legion.json"},
        "minecraft:experience_reward": {"on_death": "query.last_hit_by_player ? 6 : 0"},
        "minecraft:equipment": {"table": "loot_tables/ww2/legion_gear.json",
                                "slot_drop_chance": [{"slot": "slot.weapon.mainhand", "drop_chance": 0.04}]},
    })
    groups = {
        "ww2:rifleman": {**ranged(22, 1.8, 3.2), **targets(hostile_to),
                         "minecraft:behavior.random_stroll": {"priority": 7, "speed_multiplier": 0.8}},
        "ww2:officer": {**ranged(16, 1.0, 2.0), **targets(hostile_to, 32),
                        "minecraft:health": {"value": 34, "max": 34},
                        "minecraft:behavior.random_stroll": {"priority": 7, "speed_multiplier": 0.8},
                        "minecraft:variant": {"value": 1}},
        "ww2:gunner": {**ranged(20, 1.4, 2.6), **targets(hostile_to),
                       "minecraft:type_family": {"family": ["ww2_legion", "ww2_legion_gunner", "monster", "mob"]},
                       "minecraft:behavior.find_mount": {"priority": 1, "within_radius": 24, "start_delay": 10,
                                                         "max_failed_attempts": 40, "avoid_water": True},
                       "minecraft:behavior.random_stroll": {"priority": 8, "speed_multiplier": 0.6}},
        "ww2:miner": {"minecraft:behavior.random_stroll": {"priority": 6, "speed_multiplier": 0.7, "xz_dist": 6},
                      "minecraft:behavior.melee_box_attack": {"priority": 3, "speed_multiplier": 1.1},
                      "minecraft:attack": {"damage": 3},
                      "minecraft:behavior.hurt_by_target": {"priority": 1},
                      "minecraft:health": {"value": 14, "max": 14}},
    }
    events = role_events("legion", roles)
    events["minecraft:entity_spawned"] = {"add": {"component_groups": ["ww2:rifleman"]}}
    write(os.path.join(BP, "entities", "legion.json"), {"format_version": EFMT, "minecraft:entity": {
        "description": {"identifier": "ww2:legion", "is_spawnable": True, "is_summonable": True,
                        "spawn_category": "monster",
                        "properties": {"ww2:role": {"type": "int", "range": [0, 3], "default": 0,
                                                    "client_sync": True}}},
        "component_groups": groups, "components": comps, "events": events}})
    write(os.path.join(BP, "loot_tables", "ww2", "legion.json"), {"pools": [
        {"rolls": 1, "entries": [{"type": "item", "name": "ww2:rifle_round", "weight": 3,
                                  "functions": [{"function": "set_count", "count": {"min": 2, "max": 6}}]},
                                 {"type": "empty", "weight": 2}]},
        {"rolls": 1, "entries": [{"type": "item", "name": "minecraft:emerald", "weight": 1},
                                 {"type": "item", "name": "minecraft:iron_ingot", "weight": 1},
                                 {"type": "empty", "weight": 6}]},
    ]})
    write(os.path.join(BP, "loot_tables", "ww2", "legion_gear.json"), {"pools": [
        {"rolls": 1, "entries": [{"type": "item", "name": "ww2:bolt_rifle", "weight": 1}]}]})


# ---------------------------------------------------------------------------
# Allied soldier (recruited villager)
# ---------------------------------------------------------------------------
def ally():
    roles = ["rifleman", "gunner", "medic"]
    comps = base_mob(["ww2_ally", "ww2_ally_soldier", "mob"], 30, 0.33)
    comps.update(same_faction_immunity("ww2_ally"))
    comps["minecraft:damage_sensor"]["triggers"].insert(0, {"on_damage": {"filters": fam("player")}, "deals_damage": "no"})
    comps.update({
        "minecraft:tameable": {"probability": 0.0, "tame_items": ["minecraft:structure_void"],
                               "tame_event": {"event": "ww2:on_tame", "target": "self"}},
        "minecraft:behavior.hurt_by_target": {"priority": 1, "entity_types": {
            "filters": fam("ww2_legion"), "max_dist": 48}},
        "minecraft:behavior.owner_hurt_by_target": {"priority": 1},
        "minecraft:behavior.owner_hurt_target": {"priority": 2},
        **targets(["ww2_legion"], 28, 3),
        "minecraft:equipment": {"table": "loot_tables/ww2/ally_gear.json"},
        "minecraft:healable": {"items": [{"item": "minecraft:bread", "heal_amount": 6},
                                         {"item": "minecraft:cooked_beef", "heal_amount": 8}]},
    })
    groups = {
        "ww2:rifleman": {**ranged(22, 1.4, 2.6, 4)},
        "ww2:gunner": {**ranged(18, 1.8, 3.0, 4),
                       "minecraft:type_family": {"family": ["ww2_ally", "ww2_ally_soldier", "ww2_ally_gunner", "mob"]}},
        "ww2:medic": {**ranged(14, 2.2, 3.5, 4)},
        "ww2:tamed": {"minecraft:is_tamed": {}},
        "ww2:follow": {"minecraft:behavior.follow_owner": {"priority": 5, "speed_multiplier": 1.1, "start_distance": 8,
                                                           "stop_distance": 3}},
        "ww2:hold": {"minecraft:behavior.random_look_around": {"priority": 9}},
        "ww2:man": {"minecraft:behavior.find_mount": {"priority": 2, "within_radius": 24, "start_delay": 5,
                                                      "max_failed_attempts": 40, "avoid_water": True}},
    }
    events = role_events("ally", roles)
    events["minecraft:entity_spawned"] = {"add": {"component_groups": ["ww2:rifleman", "ww2:follow"]}}
    events["ww2:on_tame"] = {"add": {"component_groups": ["ww2:tamed"]}}
    events["ww2:order_follow"] = {"remove": {"component_groups": ["ww2:hold", "ww2:man"]},
                                  "add": {"component_groups": ["ww2:follow"]}, "set_property": {"ww2:order": 0}}
    events["ww2:order_hold"] = {"remove": {"component_groups": ["ww2:follow", "ww2:man"]},
                                "add": {"component_groups": ["ww2:hold"]}, "set_property": {"ww2:order": 1}}
    events["ww2:order_man"] = {"remove": {"component_groups": ["ww2:follow", "ww2:hold"]},
                               "add": {"component_groups": ["ww2:man"]}, "set_property": {"ww2:order": 2}}
    write(os.path.join(BP, "entities", "ally_soldier.json"), {"format_version": EFMT, "minecraft:entity": {
        "description": {"identifier": "ww2:ally_soldier", "is_spawnable": True, "is_summonable": True,
                        "properties": {
                            "ww2:role": {"type": "int", "range": [0, 2], "default": 0, "client_sync": True},
                            "ww2:order": {"type": "int", "range": [0, 2], "default": 0, "client_sync": False}}},
        "component_groups": groups, "components": comps, "events": events}})
    write(os.path.join(BP, "loot_tables", "ww2", "ally_gear.json"), {"pools": [
        {"rolls": 1, "entries": [{"type": "item", "name": "ww2:bolt_rifle", "weight": 1}]}]})


# ---------------------------------------------------------------------------
# Turrets: sentry MG and AA gun. Script-driven aiming/firing (stations/turrets.js).
# ---------------------------------------------------------------------------
def turret(ident, families, health, seat_y, size):
    comps = {
        "minecraft:type_family": {"family": ["ww2_turret", *families, "inanimate"]},
        "minecraft:health": {"value": health, "max": health},
        "minecraft:collision_box": {"width": size, "height": 1.2},
        "minecraft:physics": {},
        "minecraft:pushable": {"is_pushable": False, "is_pushable_by_piston": False},
        "minecraft:knockback_resistance": {"value": 1.0},
        "minecraft:movement": {"value": 0.0},
        "minecraft:persistent": {},
        "minecraft:fire_immune": {},
        "minecraft:damage_sensor": {"triggers": [{"cause": "fall", "deals_damage": "no"},
                                                 {"cause": "suffocation", "deals_damage": "no"}]},
        "minecraft:rideable": {"seat_count": 1, "family_types": ["player", "ww2_ally_gunner"],
                               "interact_text": "action.interact.ww2_man", "pull_in_entities": False,
                               "seats": {"position": [0.0, seat_y, -0.55], "lock_rider_rotation": 0}},
    }
    groups = {
        "ww2:allied": {"minecraft:type_family": {"family": ["ww2_turret", *families, "ww2_ally", "inanimate"]},
                       "minecraft:rideable": {"seat_count": 1, "family_types": ["player", "ww2_ally_gunner"],
                                              "interact_text": "action.interact.ww2_man", "pull_in_entities": False,
                                              "seats": {"position": [0.0, seat_y, -0.55]}}},
        "ww2:legion": {"minecraft:type_family": {"family": ["ww2_turret", *families, "ww2_legion", "inanimate"]},
                       "minecraft:rideable": {"seat_count": 1, "family_types": ["player", "ww2_legion_gunner"],
                                              "interact_text": "action.interact.ww2_man", "pull_in_entities": False,
                                              "seats": {"position": [0.0, seat_y, -0.55]}}},
    }
    events = {
        "minecraft:entity_spawned": {"add": {"component_groups": ["ww2:allied"]}},
        "ww2:set_allied": {"remove": {"component_groups": ["ww2:legion"]}, "add": {"component_groups": ["ww2:allied"]},
                           "set_property": {"ww2:faction": 0}},
        "ww2:set_legion": {"remove": {"component_groups": ["ww2:allied"]}, "add": {"component_groups": ["ww2:legion"]},
                           "set_property": {"ww2:faction": 1}},
    }
    short = ident.split(":")[1]
    write(os.path.join(BP, "entities", f"{short}.json"), {"format_version": EFMT, "minecraft:entity": {
        "description": {"identifier": ident, "is_spawnable": True, "is_summonable": True,
                        "properties": {"ww2:faction": {"type": "int", "range": [0, 1], "default": 0,
                                                       "client_sync": True}}},
        "component_groups": groups, "components": comps, "events": events}})


# ---------------------------------------------------------------------------
# Aircraft (flight is scripted in aircraft/planes.js)
# ---------------------------------------------------------------------------
def plane(ident, health, width, seats=1):
    comps = {
        "minecraft:type_family": {"family": ["ww2_plane", "inanimate"]},
        "minecraft:health": {"value": health, "max": health},
        "minecraft:collision_box": {"width": width, "height": 1.4},
        "minecraft:physics": {"has_gravity": True},
        "minecraft:pushable": {"is_pushable": False, "is_pushable_by_piston": False},
        "minecraft:knockback_resistance": {"value": 1.0},
        "minecraft:persistent": {},
        "minecraft:fire_immune": {},
        "minecraft:damage_sensor": {"triggers": [{"cause": "fall", "deals_damage": "no"},
                                                 {"cause": "fly_into_wall", "deals_damage": "no"},
                                                 {"cause": "suffocation", "deals_damage": "no"}]},
        "minecraft:rideable": {"seat_count": seats, "family_types": ["player"], "interact_text": "action.interact.ww2_fly",
                               "pull_in_entities": False, "seats": {"position": [0.0, 0.7, 0.2]}},
    }
    groups = {
        "ww2:airborne": {"minecraft:physics": {"has_gravity": False}},
        "ww2:grounded": {"minecraft:physics": {"has_gravity": True}},
    }
    events = {
        "ww2:takeoff": {"remove": {"component_groups": ["ww2:grounded"]}, "add": {"component_groups": ["ww2:airborne"]}},
        "ww2:land": {"remove": {"component_groups": ["ww2:airborne"]}, "add": {"component_groups": ["ww2:grounded"]}},
        "ww2:set_allied": {"set_property": {"ww2:faction": 0}},
        "ww2:set_legion": {"set_property": {"ww2:faction": 1}},
    }
    short = ident.split(":")[1]
    write(os.path.join(BP, "entities", f"{short}.json"), {"format_version": EFMT, "minecraft:entity": {
        "description": {"identifier": ident, "is_spawnable": True, "is_summonable": True,
                        "properties": {"ww2:faction": {"type": "int", "range": [0, 1], "default": 0,
                                                       "client_sync": True}}},
        "component_groups": groups, "components": comps, "events": events}})


def marker():
    write(os.path.join(BP, "entities", "map_marker.json"), {"format_version": EFMT, "minecraft:entity": {
        "description": {"identifier": "ww2:map_marker", "is_spawnable": False, "is_summonable": True,
                        "properties": {"ww2:icon": {"type": "int", "range": [0, 15], "default": 0,
                                                    "client_sync": True},
                                       "ww2:size": {"type": "int", "range": [0, 3], "default": 1,
                                                    "client_sync": True}}},
        "components": {
            "minecraft:type_family": {"family": ["ww2_marker", "inanimate"]},
            "minecraft:collision_box": {"width": 0.2, "height": 0.1},
            "minecraft:physics": {"has_gravity": False, "has_collision": False},
            "minecraft:pushable": {"is_pushable": False, "is_pushable_by_piston": False},
            "minecraft:health": {"value": 1, "max": 1},
            "minecraft:damage_sensor": {"triggers": [{"cause": "all", "deals_damage": "no"}]},
            "minecraft:fire_immune": {},
            "minecraft:persistent": {},
        }}})


def projectile(ident, damage, power, gravity, on_hit_extra=None, families=("projectile",)):
    on_hit = {"impact_damage": {"damage": {"min": damage, "max": damage}, "knockback": True, "destroy_on_hit": True}, "remove_on_hit": {}}
    if on_hit_extra is not None:
        on_hit = on_hit_extra
    short = ident.split(":")[1]
    write(os.path.join(BP, "entities", f"{short}.json"), {"format_version": EFMT, "minecraft:entity": {
        "description": {"identifier": ident, "is_spawnable": False, "is_summonable": True,
                        "runtime_identifier": "minecraft:snowball"},
        "components": {
            "minecraft:type_family": {"family": list(families)},
            "minecraft:collision_box": {"width": 0.25, "height": 0.25},
            "minecraft:physics": {},
            "minecraft:projectile": {"on_hit": on_hit, "power": power, "gravity": gravity,
                                     "uncertainty_base": 4, "uncertainty_multiplier": 1, "anchor": "eye_height",
                                     "offset": [0, -0.1, 0]},
            "minecraft:pushable": {"is_pushable": False, "is_pushable_by_piston": False},
        }}})


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------
def humanoid_geo():
    bones = [
        {"name": "root", "pivot": [0, 0, 0]},
        {"name": "waist", "parent": "root", "pivot": [0, 12, 0]},
        {"name": "body", "parent": "waist", "pivot": [0, 24, 0],
         "cubes": [{"origin": [-4, 12, -2], "size": [8, 12, 4], "uv": [16, 16]}]},
        {"name": "head", "parent": "body", "pivot": [0, 24, 0],
         "cubes": [{"origin": [-4, 24, -4], "size": [8, 8, 8], "uv": [0, 0]}]},
        {"name": "hat", "parent": "head", "pivot": [0, 24, 0],
         "cubes": [{"origin": [-4, 24, -4], "size": [8, 8, 8], "uv": [32, 0], "inflate": 0.6}]},
        {"name": "rightArm", "parent": "body", "pivot": [-5, 22, 0],
         "cubes": [{"origin": [-8, 12, -2], "size": [4, 12, 4], "uv": [40, 16]}]},
        {"name": "rightItem", "parent": "rightArm", "pivot": [-6, 15, 1]},
        {"name": "leftArm", "parent": "body", "pivot": [5, 22, 0],
         "cubes": [{"origin": [4, 12, -2], "size": [4, 12, 4], "uv": [32, 48]}]},
        {"name": "leftItem", "parent": "leftArm", "pivot": [6, 15, 1]},
        {"name": "rightLeg", "parent": "root", "pivot": [-1.9, 12, 0],
         "cubes": [{"origin": [-3.9, 0, -2], "size": [4, 12, 4], "uv": [0, 16]}]},
        {"name": "leftLeg", "parent": "root", "pivot": [1.9, 12, 0],
         "cubes": [{"origin": [-0.1, 0, -2], "size": [4, 12, 4], "uv": [16, 48]}]},
    ]
    return {"description": {"identifier": "geometry.ww2.humanoid", "texture_width": 64, "texture_height": 64,
                            "visible_bounds_width": 2, "visible_bounds_height": 3, "visible_bounds_offset": [0, 1, 0]},
            "bones": bones}


def pcube(origin, size, color, rotation=None, pivot=None):
    """Cube whose every face samples one flat colour from the 32x32 palette."""
    cx, cy = (color % 8) * 4 + 1, (color // 8) * 4 + 1
    face = {"uv": [cx, cy], "uv_size": [2, 2]}
    c = {"origin": origin, "size": size,
         "uv": {f: dict(face) for f in ("north", "south", "east", "west", "up", "down")}}
    if rotation:
        c["rotation"] = rotation
        c["pivot"] = pivot or origin
    return c


def pgeo(ident, bones, w=4, h=3):
    return {"description": {"identifier": ident, "texture_width": 32, "texture_height": 32,
                            "visible_bounds_width": w, "visible_bounds_height": h, "visible_bounds_offset": [0, 1, 0]},
            "bones": bones}


# palette indices: 0 body 1 dark 2 metal 3 glass 4 insignia-a 5 insignia-b 6 accent 7 black
# 8 wood 9 sand 10 tire 11 red 12 yellow 13 white 14 green 15 blue
def sentry_geo():
    return pgeo("geometry.ww2.sentry", [
        {"name": "root", "pivot": [0, 0, 0], "cubes": [
            pcube([-8, 0, -8], [16, 4, 16], 9),  # sandbag base
            pcube([-1, 4, -1], [2, 8, 2], 2),  # post
        ]},
        {"name": "gun", "parent": "root", "pivot": [0, 13, 0], "cubes": [
            pcube([-2, 11, -4], [4, 4, 9], 1),  # receiver
            pcube([-0.5, 12.5, -18], [1, 1, 14], 7),  # barrel
            pcube([-5, 10, -6], [10, 8, 1], 0),  # shield
            pcube([-1, 9, 4], [2, 3, 3], 8),  # stock
        ]},
    ], 3, 2)


def aa_geo():
    return pgeo("geometry.ww2.aa_gun", [
        {"name": "root", "pivot": [0, 0, 0], "cubes": [
            pcube([-12, 0, -12], [24, 3, 24], 9),
            pcube([-6, 3, -6], [12, 4, 12], 1),
        ]},
        {"name": "mount", "parent": "root", "pivot": [0, 10, 0], "cubes": [
            pcube([-5, 7, -5], [10, 6, 10], 0),
            pcube([-4, 11, -4], [1, 1, 22], 7, rotation=[40, 0, 0], pivot=[0, 12, 0]),
            pcube([3, 11, -4], [1, 1, 22], 7, rotation=[40, 0, 0], pivot=[0, 12, 0]),
            pcube([-1, 13, 2], [2, 2, 4], 2),
        ]},
    ], 4, 3)


def fighter_geo():
    return pgeo("geometry.ww2.fighter", [
        {"name": "root", "pivot": [0, 0, 0], "cubes": [
            pcube([-3, 4, -14], [6, 6, 26], 0),  # fuselage
            pcube([-2, 10, -4], [4, 3, 6], 3),  # canopy
            pcube([-20, 6, -6], [40, 1, 8], 0),  # wings
            pcube([-13, 6.1, -5], [4, 1, 6], 4),  # roundel L
            pcube([9, 6.1, -5], [4, 1, 6], 4),  # roundel R
            pcube([-8, 7, 9], [16, 1, 4], 0),  # tailplane
            pcube([-0.5, 8, 8], [1, 7, 5], 1),  # fin
            pcube([-3, 0, -6], [1, 4, 1], 7), pcube([2, 0, -6], [1, 4, 1], 7),  # gear
            pcube([-3.5, -1, -7], [2, 2, 3], 10), pcube([1.5, -1, -7], [2, 2, 3], 10),
        ]},
        {"name": "prop", "parent": "root", "pivot": [0, 7, -15], "cubes": [
            pcube([-0.5, 1, -15.5], [1, 12, 1], 7), pcube([-6, 6.5, -15.5], [12, 1, 1], 7)]},
    ], 5, 3)


def bomber_geo():
    return pgeo("geometry.ww2.bomber", [
        {"name": "root", "pivot": [0, 0, 0], "cubes": [
            pcube([-4, 4, -20], [8, 8, 38], 0),
            pcube([-3, 12, -16], [6, 3, 8], 3),
            pcube([-30, 8, -8], [60, 1, 12], 0),
            pcube([-22, 9.1, -6], [5, 1, 7], 4), pcube([17, 9.1, -6], [5, 1, 7], 4),
            pcube([-15, 5, -12], [5, 5, 8], 1), pcube([10, 5, -12], [5, 5, 8], 1),  # engines
            pcube([-12, 9, 14], [24, 1, 5], 0),
            pcube([-0.5, 10, 13], [1, 9, 6], 1),
            pcube([-2, 3, -6], [4, 1, 10], 7),  # bomb bay doors
            pcube([-4, 0, -10], [1, 4, 1], 7), pcube([3, 0, -10], [1, 4, 1], 7),
            pcube([-4.5, -1, -11], [2, 2, 3], 10), pcube([2.5, -1, -11], [2, 2, 3], 10),
        ]},
        {"name": "prop", "parent": "root", "pivot": [-12.5, 7.5, -13], "cubes": [
            pcube([-13, 2, -13.5], [1, 11, 1], 7)]},
        {"name": "prop2", "parent": "root", "pivot": [12.5, 7.5, -13], "cubes": [
            pcube([12, 2, -13.5], [1, 11, 1], 7)]},
    ], 7, 4)


def small_geo(ident, size, color):
    s = size
    return pgeo(ident, [{"name": "root", "pivot": [0, 0, 0],
                         "cubes": [pcube([-s / 2, 0, -s / 2], [s, s, s * (2 if "bomb" in ident else 1)], color)]}], 1, 1)


def marker_geo():
    face = {"uv": [0, 16], "uv_size": [16, -16]}
    return {"description": {"identifier": "geometry.ww2.marker", "texture_width": 16, "texture_height": 16,
                            "visible_bounds_width": 2, "visible_bounds_height": 1, "visible_bounds_offset": [0, 0, 0]},
            "bones": [{"name": "root", "pivot": [0, 0, 0], "cubes": [
                {"origin": [-8, 0.5, -8], "size": [16, 0, 16],
                 "uv": {"up": dict(face), "down": dict(face)}}]}]}


def satchel_block_geo():
    return {"format_version": "1.21.0", "minecraft:geometry": [{
        "description": {"identifier": "geometry.ww2.satchel", "texture_width": 16, "texture_height": 16},
        "bones": [{"name": "root", "pivot": [0, 0, 0], "cubes": [
            {"origin": [-5, 0, -5], "size": [10, 6, 10], "uv": {
                f: {"uv": [0, 0], "uv_size": [16, 16]} for f in ("north", "south", "east", "west", "up", "down")}}]}]}]}


def client_entity(ident, textures, geometry, rc, material="entity_alphatest", animations=None, animate=None,
                  pre=None, egg=None, extra=None):
    desc = {"identifier": ident, "materials": {"default": material}, "textures": textures,
            "geometry": {"default": geometry}, "render_controllers": [rc]}
    scripts = {}
    if pre:
        scripts["pre_animation"] = pre
    if animate:
        scripts["animate"] = animate
    if scripts:
        desc["scripts"] = scripts
    if animations:
        desc["animations"] = animations
    if egg:
        desc["spawn_egg"] = {"base_color": egg[0], "overlay_color": egg[1]}
    if extra:
        desc.update(extra)
    short = ident.split(":")[1]
    write(os.path.join(RP, "entity", f"{short}.entity.json"),
          {"format_version": "1.10.0", "minecraft:client_entity": {"description": desc}})


HUMANOID_ANIMS = {
    "look": "animation.ww2.humanoid.look",
    "walk": "animation.ww2.humanoid.walk",
    "aim": "animation.ww2.humanoid.aim",
    "ride": "animation.ww2.humanoid.ride",
}
HUMANOID_ANIMATE = ["look", {"walk": "!q.is_riding"}, {"aim": "q.has_target || q.is_riding"}, {"ride": "q.is_riding"}]


def gen_client():
    geos = [humanoid_geo(), sentry_geo(), aa_geo(), fighter_geo(), bomber_geo(), marker_geo(),
            small_geo("geometry.ww2.bullet", 1, 12), small_geo("geometry.ww2.grenade", 3, 14),
            small_geo("geometry.ww2.bomb", 4, 1)]
    write(os.path.join(RP, "models", "entity", "ww2.geo.json"), {"format_version": "1.12.0", "minecraft:geometry": geos})
    write(os.path.join(RP, "models", "blocks", "satchel.geo.json"), satchel_block_geo())

    write(os.path.join(RP, "animations", "ww2_humanoid.animation.json"), {"format_version": "1.8.0", "animations": {
        "animation.ww2.humanoid.look": {"loop": True, "bones": {
            "head": {"relative_to": {"rotation": "entity"},
                     "rotation": ["q.target_x_rotation", "q.target_y_rotation", 0]}}},
        "animation.ww2.humanoid.walk": {"loop": True, "bones": {
            "leftLeg": {"rotation": ["-v.tcos0 * 1.4", 0, 0]},
            "rightLeg": {"rotation": ["v.tcos0 * 1.4", 0, 0]},
            "leftArm": {"rotation": ["v.tcos0 * 0.8", 0, 0]},
            "rightArm": {"rotation": ["-v.tcos0 * 0.8", 0, 0]}}},
        "animation.ww2.humanoid.aim": {"loop": True, "bones": {
            "rightArm": {"rotation": ["-85 + q.target_x_rotation", "-10 + q.target_y_rotation", 0]},
            "leftArm": {"rotation": ["-85 + q.target_x_rotation", "35 + q.target_y_rotation", 0]}}},
        "animation.ww2.humanoid.ride": {"loop": True, "bones": {
            "rightLeg": {"rotation": [-80, 15, 0]}, "leftLeg": {"rotation": [-80, -15, 0]}}},
    }})
    write(os.path.join(RP, "animations", "ww2_vehicles.animation.json"), {"format_version": "1.8.0", "animations": {
        "animation.ww2.marker.scale": {"loop": True, "bones": {
            "root": {"scale": "0.5 + q.property('ww2:size') * 0.35"}}},
        "animation.ww2.prop.spin": {"loop": True, "bones": {
            "prop": {"rotation": [0, 0, "q.anim_time * 1440"]},
            "prop2": {"rotation": [0, 0, "q.anim_time * -1440"]}}},
    }})
    pre_walk = ["v.tcos0 = (Math.cos(q.modified_distance_moved * 38.17) * q.modified_move_speed / 1.0) * 57.3;"]

    # Render controllers
    rcs = {
        "controller.render.ww2.legion": {
            "arrays": {"textures": {"Array.skins": ["Texture.rifleman", "Texture.officer", "Texture.gunner",
                                                    "Texture.miner"]}},
            "geometry": "Geometry.default", "materials": [{"*": "Material.default"}],
            "textures": ["Array.skins[q.property('ww2:role')]"]},
        "controller.render.ww2.ally": {
            "arrays": {"textures": {"Array.skins": ["Texture.rifleman", "Texture.gunner", "Texture.medic"]}},
            "geometry": "Geometry.default", "materials": [{"*": "Material.default"}],
            "textures": ["Array.skins[q.property('ww2:role')]"]},
        "controller.render.ww2.faction": {
            "arrays": {"textures": {"Array.skins": ["Texture.allied", "Texture.legion"]}},
            "geometry": "Geometry.default", "materials": [{"*": "Material.default"}],
            "textures": ["Array.skins[q.property('ww2:faction')]"]},
        "controller.render.ww2.simple": {
            "geometry": "Geometry.default", "materials": [{"*": "Material.default"}],
            "textures": ["Texture.default"]},
        "controller.render.ww2.marker": {
            "arrays": {"textures": {"Array.icons": [f"Texture.{k}" for k in MARKER_ICONS]}},
            "geometry": "Geometry.default", "materials": [{"*": "Material.default"}],
            "textures": ["Array.icons[q.property('ww2:icon')]"],
            "light_color_multiplier": 1.0, "ignore_lighting": True},
    }
    write(os.path.join(RP, "render_controllers", "ww2.render_controllers.json"),
          {"format_version": "1.10.0", "render_controllers": rcs})

    T = "textures/entity/ww2/"
    client_entity("ww2:legion", {r: T + f"legion_{r}" for r in ["rifleman", "officer", "gunner", "miner"]},
                  "geometry.ww2.humanoid", "controller.render.ww2.legion", animations=HUMANOID_ANIMS,
                  animate=HUMANOID_ANIMATE, pre=pre_walk, egg=["#696e6c", "#962020"],
                  extra={"enable_attachables": True})
    client_entity("ww2:ally_soldier", {r: T + f"ally_{r}" for r in ["rifleman", "gunner", "medic"]},
                  "geometry.ww2.humanoid", "controller.render.ww2.ally", animations=HUMANOID_ANIMS,
                  animate=HUMANOID_ANIMATE, pre=pre_walk, egg=["#6e703c", "#3c5aa0"],
                  extra={"enable_attachables": True})
    fac_tex = {"allied": T + "palette_allied", "legion": T + "palette_legion"}
    client_entity("ww2:sentry", fac_tex, "geometry.ww2.sentry", "controller.render.ww2.faction", material="entity",
                  egg=["#7a7a7a", "#3c5aa0"])
    client_entity("ww2:aa_gun", fac_tex, "geometry.ww2.aa_gun", "controller.render.ww2.faction", material="entity",
                  egg=["#7a7a7a", "#e6c83c"])
    prop = {"spin": "animation.ww2.prop.spin"}
    client_entity("ww2:fighter", fac_tex, "geometry.ww2.fighter", "controller.render.ww2.faction", material="entity",
                  animations=prop, animate=[{"spin": "q.has_rider || q.is_moving"}], egg=["#626e3e", "#3c50aa"])
    client_entity("ww2:bomber", fac_tex, "geometry.ww2.bomber", "controller.render.ww2.faction", material="entity",
                  animations=prop, animate=[{"spin": "q.has_rider || q.is_moving"}], egg=["#626e3e", "#e6c83c"])
    client_entity("ww2:nuke_bomber", {"default": T + "palette_nuke"}, "geometry.ww2.bomber",
                  "controller.render.ww2.simple", material="entity", animations=prop, animate=["spin"],
                  egg=["#3c3c40", "#e6cd3c"])
    client_entity("ww2:map_marker", {k: T + f"markers/{k}" for k in MARKER_ICONS}, "geometry.ww2.marker",
                  "controller.render.ww2.marker", material="entity_alphatest",
                  animations={"scale": "animation.ww2.marker.scale"}, animate=["scale"])
    client_entity("ww2:bullet", {"default": T + "projectiles"}, "geometry.ww2.bullet", "controller.render.ww2.simple",
                  material="entity")
    client_entity("ww2:grenade_projectile", {"default": T + "projectiles"}, "geometry.ww2.grenade",
                  "controller.render.ww2.simple", material="entity")
    client_entity("ww2:bomb", {"default": T + "projectiles"}, "geometry.ww2.bomb", "controller.render.ww2.simple",
                  material="entity")

    # Hazmat armor attachables
    pieces = {"hazmat_helmet": ("helmet", 1, "helmet"), "hazmat_chest": ("chestplate", 1, "chest"),
              "hazmat_legs": ("leggings", 2, "leg"), "hazmat_boots": ("boots", 1, "boot")}
    for item, (geo, layer, var) in pieces.items():
        write(os.path.join(RP, "attachables", f"{item}.json"), {"format_version": "1.10.0", "minecraft:attachable": {
            "description": {
                "identifier": f"ww2:{item}",
                "materials": {"default": "armor", "enchanted": "armor_enchanted"},
                "textures": {"default": f"textures/models/armor/hazmat_layer_{layer}",
                             "enchanted": "textures/misc/enchanted_item_glint"},
                "geometry": {"default": f"geometry.humanoid.armor.{geo}"},
                "scripts": {"parent_setup": f"v.{var}_layer_visible = 0.0;"},
                "render_controllers": ["controller.render.armor"]}}})


MARKER_ICONS = ["player", "squad", "raid", "outpost_enemy", "outpost_allied", "outpost_known", "capital",
                "plane_allied", "plane_enemy", "radar_allied", "radar_enemy", "nuke_bomber", "compound"]


if __name__ == "__main__":
    legion()
    ally()
    turret("ww2:sentry", ["ww2_sentry"], 60, 0.55, 1.0)
    turret("ww2:aa_gun", ["ww2_aa"], 90, 0.75, 1.4)
    plane("ww2:fighter", 60, 2.0)
    plane("ww2:bomber", 100, 2.5)
    plane("ww2:nuke_bomber", 200, 2.5)
    marker()
    projectile("ww2:bullet", 5, 4.0, 0.0)
    projectile("ww2:grenade_projectile", 0, 1.3, 0.06, on_hit_extra={"stick_in_ground": {"shake_time": 0}},
               families=("projectile", "ww2_grenade"))
    projectile("ww2:bomb", 0, 0.1, 0.08, on_hit_extra={"stick_in_ground": {"shake_time": 0}},
               families=("projectile", "ww2_bomb"))
    gen_client()
    print("entities generated")
