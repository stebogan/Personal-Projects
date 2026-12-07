"""Generate item / block / recipe / feature JSON, RP atlases and lang from content.py."""
import json
import os

from content import ITEMS, BLOCKS, RECIPES, NS

ROOT = os.path.join(os.path.dirname(__file__), "..", "packs")
BP = os.path.join(ROOT, "WW2_BP")
RP = os.path.join(ROOT, "WW2_RP")
FMT = "1.21.90"


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def gen_items():
    icons = {}
    for short, d in ITEMS.items():
        ident = f"{NS}:{short}"
        comps = {
            "minecraft:icon": f"ww2_{short}",
            "minecraft:display_name": {"value": d["name"]},
            "minecraft:max_stack_size": d["stack"],
        }
        if d.get("hand"):
            comps["minecraft:hand_equipped"] = True
        if d.get("armor"):
            slot, prot = d["armor"]
            comps["minecraft:wearable"] = {"slot": slot, "protection": prot}
            comps["minecraft:durability"] = {"max_durability": 240}
            comps["minecraft:repairable"] = {"repair_items": [{"items": ["minecraft:leather"], "repair_amount": 60}]}
        comps.update(d.get("extra", {}))
        desc = {"identifier": ident}
        if d["cat"] != "none":
            desc["menu_category"] = {"category": d["cat"]}
        else:
            desc["menu_category"] = {"category": "none", "is_hidden_in_commands": False}
        write(os.path.join(BP, "items", f"{short}.json"),
              {"format_version": FMT, "minecraft:item": {"description": desc, "components": comps}})
        icons[f"ww2_{short}"] = {"textures": f"textures/items/{short}"}
    write(os.path.join(RP, "textures", "item_texture.json"),
          {"resource_pack_name": "ww2", "texture_name": "atlas.items", "texture_data": icons})


def mat(tex):
    if isinstance(tex, str):
        tex = {"*": tex}
    out = {}
    for face, t in tex.items():
        out[face] = {"texture": t, "render_method": "opaque"}
    return out


def gen_blocks():
    terrain = {}
    sounds = {}
    for short, d in BLOCKS.items():
        ident = f"{NS}:{short}"
        comps = {
            "minecraft:display_name": f"tile.{ident}.name",
            "minecraft:geometry": "minecraft:geometry.full_block",
            "minecraft:material_instances": mat(d["tex"]),
        }
        if d["mine"] is not None and d["mine"] < 0:
            comps["minecraft:destructible_by_mining"] = False
        else:
            comps["minecraft:destructible_by_mining"] = {"seconds_to_destroy": d["mine"]}
        if d.get("blast", 6) is None:
            comps["minecraft:destructible_by_explosion"] = False
        else:
            comps["minecraft:destructible_by_explosion"] = {"explosion_resistance": d.get("blast", 6)}
        if d.get("light"):
            comps["minecraft:light_emission"] = d["light"]
        if d.get("loot_empty"):
            comps["minecraft:loot"] = "loot_tables/ww2/empty.json"
        if d.get("comp"):
            comps[d["comp"]] = {}
        if d.get("tick"):
            comps["minecraft:tick"] = {"interval_range": d["tick"], "looping": True}
        if d.get("loot"):
            comps["minecraft:loot"] = d["loot"]
        comps.update(d.get("extra", {}))
        if d.get("small"):
            comps["minecraft:geometry"] = "geometry.ww2.satchel"
            comps["minecraft:collision_box"] = {"origin": [-5, 0, -5], "size": [10, 6, 10]}
            comps["minecraft:selection_box"] = {"origin": [-5, 0, -5], "size": [10, 6, 10]}
            comps["minecraft:material_instances"] = {"*": {"texture": "ww2_satchel", "render_method": "alpha_test"}}
        desc = {"identifier": ident, "menu_category": {"category": "construction"}}
        if d.get("states"):
            desc["states"] = d["states"]
        block = {"description": desc, "components": comps}
        if d.get("perm_tex"):
            block["permutations"] = [
                {"condition": cond, "components": {"minecraft:material_instances": mat(t)}}
                for cond, t in d["perm_tex"].items()
            ]
        write(os.path.join(BP, "blocks", f"{short}.json"), {"format_version": d.get("fmt", FMT), "minecraft:block": block})
        texs = d["tex"].values() if isinstance(d["tex"], dict) else [d["tex"]]
        for t in list(texs) + [t for pt in d.get("perm_tex", {}).values() for t in pt.values()]:
            terrain[t] = {"textures": f"textures/blocks/{t[4:]}"}
        sounds[ident] = {"sound": "stone" if "ore" in short or short in ("spawn_beacon", "sandbags") else "metal"}
    sounds[f"{NS}:sandbags"] = {"sound": "sand"}
    write(os.path.join(RP, "textures", "terrain_texture.json"),
          {"resource_pack_name": "ww2", "texture_name": "atlas.terrain", "padding": 8, "num_mip_levels": 4,
           "texture_data": terrain})
    write(os.path.join(RP, "blocks.json"), {"format_version": "1.21.40", **sounds})
    write(os.path.join(BP, "loot_tables", "ww2", "empty.json"), {"pools": []})
    write(os.path.join(BP, "loot_tables", "ww2", "nuke_block.json"),
          {"pools": [{"rolls": 1, "entries": [{"type": "item", "name": "ww2:nuke", "weight": 1}]}]})


def key_entry(v):
    return {"tag": v[1:]} if v.startswith("#") else {"item": v}


def gen_recipes():
    for r in RECIPES:
        ident = f"{NS}:{r['id']}"
        result = {"item": r["out"], "count": r.get("count", 1)}
        if "shapeless" in r:
            body = {"minecraft:recipe_shapeless": {
                "description": {"identifier": ident}, "tags": ["crafting_table"],
                "ingredients": [key_entry(i) for i in r["shapeless"]], "result": result}}
        else:
            body = {"minecraft:recipe_shaped": {
                "description": {"identifier": ident}, "tags": ["crafting_table"],
                "pattern": r["pattern"], "key": {k: key_entry(v) for k, v in r["key"].items()}, "result": result}}
        write(os.path.join(BP, "recipes", f"{r['id']}.json"), {"format_version": "1.20.10", **body})


def gen_features():
    # Uranium ore: same depth band / rarity profile as diamond.
    write(os.path.join(BP, "features", "uranium_ore_feature.json"), {
        "format_version": "1.13.0",
        "minecraft:ore_feature": {
            "description": {"identifier": "ww2:uranium_ore_feature"},
            "count": 5,
            "replace_rules": [
                {"places_block": "ww2:uranium_ore",
                 "may_replace": ["minecraft:stone", "minecraft:granite", "minecraft:diorite", "minecraft:andesite",
                                 "minecraft:tuff"]},
                {"places_block": "ww2:deepslate_uranium_ore", "may_replace": ["minecraft:deepslate"]},
            ],
        },
    })
    write(os.path.join(BP, "feature_rules", "uranium_ore_rule.json"), {
        "format_version": "1.13.0",
        "minecraft:feature_rules": {
            "description": {"identifier": "ww2:uranium_ore_rule", "places_feature": "ww2:uranium_ore_feature"},
            "conditions": {
                "placement_pass": "underground_pass",
                "minecraft:biome_filter": [{"test": "has_biome_tag", "operator": "==", "value": "overworld"}],
            },
            "distribution": {
                "iterations": 4,
                "coordinate_eval_order": "zyx",
                "x": {"distribution": "uniform", "extent": [0, 16]},
                "y": {"distribution": "triangle", "extent": [-64, 16]},
                "z": {"distribution": "uniform", "extent": [0, 16]},
            },
        },
    })


ENTITY_NAMES = {
    "legion": "Grey Legion Soldier",
    "ally_soldier": "Allied Soldier",
    "sentry": "Sentry Machine Gun",
    "aa_gun": "Anti-Aircraft Gun",
    "fighter": "Fighter Plane",
    "bomber": "Bomber",
    "nuke_bomber": "Legion Nuke Bomber",
    "map_marker": "Map Marker",
    "bullet": "Bullet",
    "grenade_projectile": "Grenade",
    "bomb": "Aerial Bomb",
}


def gen_lang():
    lines = ["## WW2 Simulator"]
    for short, d in BLOCKS.items():
        lines.append(f"tile.{NS}:{short}.name={d['name']}")
    for short, d in ITEMS.items():
        lines.append(f"item.{NS}:{short}={d['name']}")
        lines.append(f"item.{NS}:{short}.name={d['name']}")
    for short, n in ENTITY_NAMES.items():
        lines.append(f"entity.{NS}:{short}.name={n}")
        lines.append(f"item.spawn_egg.entity.{NS}:{short}.name=Spawn {n}")
    lines.append("action.interact.ww2_man=Man Gun")
    lines.append("action.interact.ww2_fly=Fly")
    os.makedirs(os.path.join(RP, "texts"), exist_ok=True)
    with open(os.path.join(RP, "texts", "en_US.lang"), "w") as f:
        f.write("\n".join(lines) + "\n")
    write(os.path.join(RP, "texts", "languages.json"), ["en_US"])
    # BP lang (pack name/desc only)
    os.makedirs(os.path.join(BP, "texts"), exist_ok=True)
    with open(os.path.join(BP, "texts", "en_US.lang"), "w") as f:
        f.write("## WW2 Simulator behavior pack\n")
    write(os.path.join(BP, "texts", "languages.json"), ["en_US"])


if __name__ == "__main__":
    gen_items()
    gen_blocks()
    gen_recipes()
    gen_features()
    gen_lang()
    print("content generated")
