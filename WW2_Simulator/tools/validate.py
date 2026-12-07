"""Static checks for the packs.

  python3 tools/validate.py [--samples PATH_TO_MOJANG_BEDROCK_SAMPLES] [--docs PATH_TO_MINECRAFT_CREATOR_DOCS]

* every JSON file parses
* every "minecraft:..." block / item / entity / effect id used in scripts exists
  (checked against @minecraft/vanilla-data from node_modules)
* every "ww2:..." id used in scripts is defined by the packs
* sound and particle ids exist (only with --samples, a checkout of
  https://github.com/Mojang/bedrock-samples)
* every texture path referenced by RP JSON exists
* every block / item / entity component is supported by the file's format_version
  and doesn't need an experimental toggle (only with --docs, a checkout of
  https://github.com/MicrosoftDocs/minecraft-creator; reads content/forms/*)
"""
import glob
import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BP = os.path.join(ROOT, "packs", "WW2_BP")
RP = os.path.join(ROOT, "packs", "WW2_RP")
VD = os.path.join(ROOT, "node_modules", "@minecraft", "vanilla-data", "lib")

errors = []


def err(msg):
    errors.append(msg)


def enum_values(fname):
    vals = set()
    path = os.path.join(VD, fname)
    if not os.path.exists(path):
        return None
    for m in re.finditer(r'=\s*"([a-z0-9_:.]+)"', open(path).read()):
        vals.add(m.group(1))
    return vals


def ver(s):
    return tuple(int(p) for p in re.findall(r"\d+", str(s))[:3])


def check_component_versions(docs):
    """A component newer than the file's format_version makes the game reject
    the component - and for blocks/items usually the whole definition."""
    kinds = {"block": ("blocks", "minecraft:block"), "item": ("items", "minecraft:item"),
             "entity": ("entities", "minecraft:entity")}
    for kind, (folder, root) in kinds.items():
        for f in glob.glob(os.path.join(BP, folder, "*.json")):
            d = json.load(open(f))
            fmt = ver(d.get("format_version", "0"))
            body = d[root]
            comp_sets = [body.get("components", {})]
            comp_sets += list(body.get("component_groups", {}).values())
            comp_sets += [p.get("components", {}) for p in body.get("permutations", [])]
            for comps in comp_sets:
                for name in comps:
                    if not name.startswith("minecraft:"):
                        continue
                    form = os.path.join(docs, "content", "forms", kind, name.replace(":", "_") + ".form.json")
                    if not os.path.exists(form):
                        continue
                    info = json.load(open(form))
                    intro = info.get("versionIntroduced")
                    rel = os.path.relpath(f, ROOT)
                    if intro and ver(intro) > fmt:
                        err(f"{rel}: {name} needs format_version >= {intro} (file is {d.get('format_version')})")
                    text = json.dumps(info)
                    m = re.search(r"Experimental toggles required: ([^\\\"]+?)\s*\(in format versions before ([0-9.]+)\)", text)
                    if m and ver(m.group(2)) > fmt:
                        err(f"{rel}: {name} needs the '{m.group(1)}' experiment below format {m.group(2)} (file is {d.get('format_version')})")
                    elif "Experimental toggles required" in text and not m:
                        err(f"{rel}: {name} requires an experimental toggle")


def main():
    samples = None
    if "--samples" in sys.argv:
        samples = sys.argv[sys.argv.index("--samples") + 1]
    docs = None
    if "--docs" in sys.argv:
        docs = sys.argv[sys.argv.index("--docs") + 1]
    if docs:
        check_component_versions(docs)

    # 1. JSON parses
    for f in glob.glob(os.path.join(ROOT, "packs", "**", "*.json"), recursive=True):
        try:
            json.load(open(f))
        except Exception as e:
            err(f"bad JSON {os.path.relpath(f, ROOT)}: {e}")

    # 2. ids defined by the packs
    ours = set()
    for f in glob.glob(os.path.join(BP, "items", "*.json")):
        ours.add(json.load(open(f))["minecraft:item"]["description"]["identifier"])
    for f in glob.glob(os.path.join(BP, "blocks", "*.json")):
        ours.add(json.load(open(f))["minecraft:block"]["description"]["identifier"])
    for f in glob.glob(os.path.join(BP, "entities", "*.json")):
        ours.add(json.load(open(f))["minecraft:entity"]["description"]["identifier"])

    blocks = enum_values("mojang-block.d.ts")
    items = enum_values("mojang-item.d.ts")
    entities = enum_values("mojang-entity.d.ts")
    effects = enum_values("mojang-effect.d.ts")
    if blocks is None:
        print("vanilla-data not installed (npm install) - skipping vanilla id checks")

    scripts = glob.glob(os.path.join(BP, "scripts", "**", "*.js"), recursive=True)
    src = {f: open(f).read() for f in scripts}
    all_src = "\n".join(src.values())
    # identifiers that aren't content ids (namespaced events, properties, components, commands...)
    not_content = re.compile(r"^ww2:(as_|set_|order_|on_|takeoff|land|debug|state|blob|build_|survey|beacon$|machine$|satchel$|"
                             r"role|faction|icon|size|order|owner|ownerName|base|ammo|fuel|bombs|nuke$|record|raid$|garrison|"
                             r"joined|captured|debug_action)")
    for f, s in src.items():
        rel = os.path.relpath(f, ROOT)
        for m in re.finditer(r'"(minecraft:[a-z0-9_]+)"', s):
            ident = m.group(1)
            if blocks is None:
                break
            if ident in blocks or ident in items or ident in entities:
                continue
            # block-state names like minecraft:cardinal_direction are fine
            if ident in ("minecraft:cardinal_direction", "minecraft:overworld", "minecraft:player", "minecraft:inventory",
                         "minecraft:riding", "minecraft:rideable", "minecraft:health", "minecraft:tameable",
                         "minecraft:type_family", "minecraft:equippable", "minecraft:sign", "minecraft:item",
                         "minecraft:xp_orb") or ident.endswith("_particle") or ident.endswith("_emitter") or \
                    ident in ("minecraft:large_explosion", "minecraft:villager_happy"):
                continue
            err(f"{rel}: unknown vanilla id {ident}")
        for m in re.finditer(r'"(ww2:[a-z0-9_]+)"', s):
            ident = m.group(1)
            if ident in ours or not_content.match(ident):
                continue
            err(f"{rel}: ww2 id not defined by the packs: {ident}")
        for m in re.finditer(r'addEffect\("([a-z_]+)"', s):
            if effects is not None and f"minecraft:{m.group(1)}" not in effects and m.group(1) not in effects:
                err(f"{rel}: unknown effect {m.group(1)}")

    # 3. sounds & particles against Mojang samples
    if samples:
        sd = json.load(open(os.path.join(samples, "resource_pack", "sounds", "sound_definitions.json")))
        sound_ids = set(sd.get("sound_definitions", sd).keys())
        try:
            sj = json.load(open(os.path.join(samples, "resource_pack", "sounds.json")))
            for grp in ("individual_event_sounds",):
                sound_ids |= set(sj.get(grp, {}).get("events", {}).keys())
        except Exception:
            pass
        parts = set()
        for pf in glob.glob(os.path.join(samples, "resource_pack", "particles", "*.json")):
            try:
                parts.add(json.load(open(pf))["particle_effect"]["description"]["identifier"])
            except Exception:
                pass
        for f, s in src.items():
            rel = os.path.relpath(f, ROOT)
            for m in re.finditer(r'playSound\(\s*"([a-z0-9_.]+)"', s):
                if m.group(1) not in sound_ids:
                    err(f"{rel}: unknown sound {m.group(1)}")
            for m in re.finditer(r'soundAll\(\s*"([a-z0-9_.]+)"', s):
                if m.group(1) not in sound_ids:
                    err(f"{rel}: unknown sound {m.group(1)}")
            for m in re.finditer(r'"(minecraft:[a-z_]+_(?:particle|emitter)|minecraft:large_explosion)"', s):
                if m.group(1) not in parts:
                    err(f"{rel}: unknown particle {m.group(1)}")
        cfg = src.get(os.path.join(BP, "scripts", "config.js"), "")
        for m in re.finditer(r'sound:\s*"([a-z0-9_.]+)"', cfg):
            if m.group(1) not in sound_ids:
                err(f"config.js: unknown sound {m.group(1)}")

    # 4. texture references
    def tex_exists(p):
        return any(os.path.exists(os.path.join(RP, p + ext)) for ext in (".png", ".tga"))

    for f in glob.glob(os.path.join(RP, "entity", "*.json")) + glob.glob(os.path.join(RP, "attachables", "*.json")):
        d = json.load(open(f))
        desc = next(iter(v for k, v in d.items() if k.startswith("minecraft:")))["description"]
        for t in desc.get("textures", {}).values():
            if t.startswith("textures/misc/"):
                continue
            if not tex_exists(t):
                err(f"{os.path.basename(f)}: missing texture {t}")
    for atlas in ("item_texture.json", "terrain_texture.json"):
        d = json.load(open(os.path.join(RP, "textures", atlas)))
        for k, v in d["texture_data"].items():
            if not tex_exists(v["textures"]):
                err(f"{atlas}: missing texture for {k}")
    # every item/block texture short name is in the atlas
    items_atlas = json.load(open(os.path.join(RP, "textures", "item_texture.json")))["texture_data"]
    for f in glob.glob(os.path.join(BP, "items", "*.json")):
        icon = json.load(open(f))["minecraft:item"]["components"].get("minecraft:icon")
        if icon and icon not in items_atlas:
            err(f"{os.path.basename(f)}: icon {icon} not in item_texture.json")
    terrain = json.load(open(os.path.join(RP, "textures", "terrain_texture.json")))["texture_data"]
    for f in glob.glob(os.path.join(BP, "blocks", "*.json")):
        blk = json.load(open(f))["minecraft:block"]
        mats = [blk["components"].get("minecraft:material_instances", {})]
        mats += [p["components"].get("minecraft:material_instances", {}) for p in blk.get("permutations", [])]
        for mi in mats:
            for face, inst in mi.items():
                if inst["texture"] not in terrain:
                    err(f"{os.path.basename(f)}: texture {inst['texture']} not in terrain_texture.json")

    # 5. geometry used by client entities exists
    geos = set()
    for f in glob.glob(os.path.join(RP, "models", "**", "*.json"), recursive=True):
        d = json.load(open(f))
        for g in d.get("minecraft:geometry", []):
            geos.add(g["description"]["identifier"])
    for f in glob.glob(os.path.join(RP, "entity", "*.json")):
        d = json.load(open(f))["minecraft:client_entity"]["description"]
        for g in d["geometry"].values():
            if g not in geos:
                err(f"{os.path.basename(f)}: missing geometry {g}")

    if errors:
        print("\n".join(errors))
        print(f"\n{len(errors)} problem(s)")
        sys.exit(1)
    print("validate: OK")


if __name__ == "__main__":
    main()
