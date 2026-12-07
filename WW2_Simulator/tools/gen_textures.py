"""Procedural placeholder art (PNG) for items, blocks, entities and map markers.

Everything is intentionally simple ("gameplay first"). Replace any PNG with real art
later - paths are stable. Grey Legion insignia is a fictional grey/red chevron.
"""
import os
import random

from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..", "packs", "WW2_RP", "textures")
rnd = random.Random(1944)

PAL = {
    ".": None,
    "k": (24, 24, 26), "g": (62, 62, 68), "G": (112, 112, 120), "s": (190, 190, 200), "S": (225, 225, 230),
    "w": (92, 58, 30), "W": (146, 98, 54), "b": (205, 165, 60), "y": (235, 205, 60), "u": (110, 235, 90),
    "U": (40, 140, 45), "r": (190, 40, 40), "R": (240, 90, 80), "o": (98, 108, 52), "O": (230, 130, 40),
    "l": (130, 80, 45), "p": (236, 230, 210), "P": (190, 180, 150), "c": (196, 112, 62), "B": (60, 90, 190),
    "h": (225, 200, 45), "H": (170, 150, 30), "v": (150, 205, 235), "n": (200, 180, 130), "e": (20, 120, 30),
}


def art(rows):
    assert len(rows) == 16, f"art needs 16 rows, got {len(rows)}"
    img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    for y, row in enumerate(rows):
        row = row.ljust(16, ".")
        for x, ch in enumerate(row[:16]):
            c = PAL.get(ch)
            if c:
                img.putpixel((x, y), c + (255,))
    return img


def save(img, *path):
    p = os.path.join(ROOT, *path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    img.save(p)


# ---------------------------------------------------------------------------
# Item icons
# ---------------------------------------------------------------------------
RIFLE = [
    "................", "...............k", "..............kg", ".............kg.", "............kg..",
    "...........kg...", "..........kgk...", ".........kgG....", "........WgkG....", ".......WWk......",
    "......WWw.......", ".....WWw........", "....WWw.........", "...wWw..........", "..wWw...........",
    "..ww............"]
SEMI = [
    "................", "...............k", "..............kg", ".............kg.", "............kg..",
    "...........kgg..", "..........kgk...", ".........kgg....", "........Wgkk....", ".......WWkgk....",
    "......WWw.kk....", ".....WWw........", "....WWw.........", "...wWw..........", "..wWw...........",
    "..ww............"]
SCOPED = [
    "................", ".........kk....k", "........kvsk..kg", ".........kk..kg.", "............kg..",
    "...........kg...", "..........kgk...", ".........kgg....", "........gggk....", ".......ggkgk....",
    "......ggg.kk....", ".....ggg........", "....ggg.........", "...kgg..........", "..kgg...........",
    "..kk............"]
PISTOL = [
    "................", "................", "................", "................", "..kkkkkkkkkkk...",
    "..kggggggggGgk..", "..kgggggggggk...", "..kkkkkwwkkk....", "......kwWk......", ".....kwWwk......",
    ".....kwWk.......", "....kwWwk.......", "....kwWk........", "....kkkk........", "................",
    "................"]
GRENADE = [
    "................", "......kk........", ".....kGGk.......", "......kk........", "......wW........",
    "......wW........", "......wW........", "......wW........", "......wW........", ".....kooUk......",
    "....koooUUk.....", "....koooUUk.....", "....koooUUk.....", "....koooUUk.....", ".....kooUk......",
    "......kk........"]
SATCHEL = [
    "................", "......llll......", ".....l....l.....", ".....l....l.....", "...llllllllll...",
    "..lPPPPPPPPPPl..", "..lPPPPllPPPPl..", "..lPPPPllPPPPl..", "..lPPPPPPPPPPl..", "..lPrrrPPPPPPl..",
    "..lPrrrPPPPPPl..", "..lPPPPPPPPPPl..", "..lllllllllll...", "................", "................",
    "................"]
ROUNDS = [
    "................", "................", "...b....b....b..", "..bbb..bbb..bbb.", "..ccc..ccc..ccc.",
    "..ccc..ccc..ccc.", "..ccc..ccc..ccc.", "..bbb..bbb..bbb.", "................", ".....b....b.....",
    "....bbb..bbb....", "....ccc..ccc....", "....ccc..ccc....", "....ccc..ccc....", "....bbb..bbb....",
    "................"]
BELT = [
    "................", "................", "..b..b..b..b..b.", ".bbbbbbbbbbbbbbb", ".cbcbcbcbcbcbcbc",
    ".cbcbcbcbcbcbcbc", ".cbcbcbcbcbcbcbc", "llllllllllllllll", "lPlPlPlPlPlPlPlP", "llllllllllllllll",
    "................", "................", "................", "................", "................",
    "................"]
SHELL = [
    "................", "......kk........", ".....kGGk.......", ".....kGGk.......", "....kGsGGk......",
    "....kGsGGk......", "....kGsGGk......", "....kGsGGk......", "....kbbbbk......", "....kbybbk......",
    "....kbybbk......", "....kbybbk......", "....kbybbk......", "....kbbbbk......", "....kkkkkk......",
    "................"]
BOMB = [
    "................", ".....kkkkk......", "....kgggggk.....", "...kgGGgggk.....", "..kgGgggggk.....",
    "..kgGgggggk.....", "..kgggggggk.....", "..kgggggggk.....", "..kgggggggk.....", "...kgggggk......",
    "....kgggk.......", ".....kgk........", "....kgkgk.......", "...kg.k.gk......", "...kk...kk......",
    "................"]
FUEL = [
    "................", ".......kk.......", "....kkkGGkkk....", "...kOOOOOOOOk...", "...kOOOOOOOOk...",
    "...kOkkkkkkOk...", "...kOkyyyykOk...", "...kOkykkykOk...", "...kOkyyyykOk...", "...kOkkkkkkOk...",
    "...kOOOOOOOOk...", "...kOOOOOOOOk...", "...kOOOOOOOOk...", "...kkkkkkkkkk...", "................",
    "................"]
CORE = [
    "................", ".....kkkkkk.....", "....kssssssk....", "...ksUUUUUUsk...", "...ksUuuuuUsk...",
    "...ksUuSSuUsk...", "...ksUuSSuUsk...", "...ksUuuuuUsk...", "...ksUUUUUUsk...", "....kssssssk....",
    ".....kkkkkk.....", "................", "................", "................", "................",
    "................"]
CASING = [
    "................", "......kkkk......", ".....kGGGGk.....", "....kGsssGGk....", "...kGssGGGGGk...",
    "...kGsGGGGGGk...", "...kGsGGGGGGk...", "...kGGGGGGGGk...", "...kGGGGGGGGk...", "...kGGGGGGGGk...",
    "....kGGGGGGk....", ".....kGGGGk.....", "....kGkGGkGk....", "...kGk.kk.kGk...", "...kk......kk...",
    "................"]
NUKE = [
    "................", "......kkkk......", ".....kyyyyk.....", "....kyykkyyk....", "...kyykyykyyk...",
    "...kykyyyykyk...", "...kyyyUUyyyk...", "...kyyUuuUyyk...", "...kyyUuuUyyk...", "...kyyyUUyyyk...",
    "....kyyyyyyk....", ".....kyyyyk.....", "....kGkyykGk....", "...kGk.kk.kGk...", "...kk......kk...",
    "................"]
PAPERS = [
    "................", "...kkkkkkkkkk...", "...kppppppppk...", "...kpkkkkkkpk...", "...kppppppppk...",
    "...kpkkkkkppk...", "...kppppppppk...", "...kpkkkkkkpk...", "...kppppppppk...", "...kpkkkppppk...",
    "...kppppppppk...", "...kpppprrrpk...", "...kppppprrpk...", "...kppppppppk...", "...kkkkkkkkkk...",
    "................"]
WHISTLE = [
    "................", "................", "................", "................", "................",
    "..........kkk...", "...kkkkkkkssk...", "..kssssssssssk..", "..ksSSSSssssk...", "..ksskkkkssk....",
    "..kssk..ksk.....", "...kk...kk......", "......ll........", ".....l..l.......", "......ll........",
    "................"]
KIT_MG = [
    "................", "................", "...kkkkkkkkkkkk.", "..kgggggggggggk.", "...kkkggkkkkkkk.",
    "......gg........", ".....kggk.......", ".....kggk.......", "....kg..gk......", "...kg....gk.....",
    "..kg......gk....", "..kk......kk....", "................", "..llllllllllll..", "..lPPPPPPPPPPl..",
    "..llllllllllll.."]
KIT_AA = [
    "................", "...........kk...", "..........kgk...", ".........kgk.kk.", "........kgk.kgk.",
    ".......kgk.kgk..", "......kgkkgk....", ".....kgggk......", "....kggggk......", "...kkkkkkkk.....",
    "...kGGGGGGk.....", "..kGGGGGGGGk....", "..kkkkkkkkkk....", "..llllllllllll..", "..lPPPPPPPPPPl..",
    "..llllllllllll.."]
DEBUG = [
    "................", "..kkkkkkkkkkkk..", "..kBBBBBBBBBBk..", "..kBSSSSSSSSBk..", "..kBSkkSSkkSBk..",
    "..kBSSSSSSSSBk..", "..kBSkkkkkkSBk..", "..kBSSSSSSSSBk..", "..kBBBBBBBBBBk..", "..kkkkkkkkkkkk..",
    "......kggk......", ".....kggggk.....", "....kkkkkkkk....", "................", "................",
    "................"]
HAZ_HELM = [
    "................", "................", ".....kkkkkk.....", "....khhhhhhk....", "...khhhhhhhhk...",
    "...khkkkkkkhk...", "...khkvvvvkhk...", "...khkvvvvkhk...", "...khkkkkkkhk...", "...khhhhhhhhk...",
    "....khhkkhhk....", ".....kkggkk.....", "......kggk......", "......kkkk......", "................",
    "................"]
HAZ_CHEST = [
    "................", "...kkk....kkk...", "..khhhkkkkhhhk..", "..khhhhhhhhhhk..", "..khhhhhhhhhhk..",
    "..kkkhhhhhhkkk..", "....khhkkhhk....", "....khhkkhhk....", "....khhhhhhk....", "....khhhhhhk....",
    "....khhhhhhk....", "....kHHHHHHk....", "....kkkkkkkk....", "................", "................",
    "................"]
HAZ_LEGS = [
    "................", "....kkkkkkkk....", "....khhhhhhk....", "....kHHHHHHk....", "....khhkkhhk....",
    "....khhkkhhk....", "....khhkkhhk....", "....khhkkhhk....", "....khhkkhhk....", "....khhkkhhk....",
    "....khhkkhhk....", "....khhkkhhk....", "....kkkkkkkk....", "................", "................",
    "................"]
HAZ_BOOTS = [
    "................", "................", "................", "................", "................",
    "................", "...kkkk..kkkk...", "...khhk..khhk...", "...khhk..khhk...", "...khhk..khhk...",
    "..khhhk..khhhk..", "..kgggk..kgggk..", "..kkkkk..kkkkk..", "................", "................",
    "................"]


def lump(base, mid, hi, speck=None, dust=False, glow=False):
    img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    cx, cy = 7.5, 8.5
    for y in range(16):
        for x in range(16):
            if dust:
                inside = y >= 8 and abs(x - 7.5) <= (y - 7) * 0.9 and y <= 13
            else:
                inside = ((x - cx) / 5.5) ** 2 + ((y - cy) / 4.8) ** 2 <= 1 + rnd.uniform(-0.15, 0.1)
            if not inside:
                continue
            c = base
            r = rnd.random()
            if r < 0.3:
                c = mid
            elif r < 0.42:
                c = hi
            if speck and rnd.random() < 0.12:
                c = speck
            img.putpixel((x, y), c + (255,))
    if glow:
        for (x, y) in [(7, 7), (8, 8), (6, 9), (9, 6)]:
            img.putpixel((x, y), (200, 255, 170, 255))
    return img


def gen_items():
    icons = {
        "bolt_rifle": art(RIFLE), "semi_rifle": art(SEMI), "scoped_ar": art(SCOPED), "pistol": art(PISTOL),
        "grenade": art(GRENADE), "satchel_charge": art(SATCHEL), "rifle_round": art(ROUNDS), "mg_belt": art(BELT),
        "aa_shell": art(SHELL), "aircraft_bomb": art(BOMB), "plane_fuel": art(FUEL), "bomb_core": art(CORE),
        "bomb_casing": art(CASING), "nuke": art(NUKE), "recruitment_papers": art(PAPERS), "whistle": art(WHISTLE),
        "sentry_kit": art(KIT_MG), "aa_kit": art(KIT_AA), "debug_tool": art(DEBUG),
        "hazmat_helmet": art(HAZ_HELM), "hazmat_chest": art(HAZ_CHEST), "hazmat_legs": art(HAZ_LEGS),
        "hazmat_boots": art(HAZ_BOOTS),
        "raw_uranium": lump((70, 90, 60), (90, 120, 70), (60, 70, 55), speck=(110, 235, 90)),
        "uranium_dust": lump((90, 170, 70), (120, 210, 90), (70, 130, 60), dust=True),
        "enriched_uranium": lump((60, 200, 60), (110, 240, 90), (30, 150, 40), glow=True),
    }
    for k, img in icons.items():
        save(img, "items", f"{k}.png")


# ---------------------------------------------------------------------------
# Block textures (16x16 procedural)
# ---------------------------------------------------------------------------
def noise_tile(base, var=14, seed=0):
    r = random.Random(seed)
    img = Image.new("RGBA", (16, 16))
    for y in range(16):
        for x in range(16):
            d = r.randint(-var, var)
            img.putpixel((x, y), tuple(max(0, min(255, c + d)) for c in base) + (255,))
    return img


def specks(img, color, n, seed, size=2):
    r = random.Random(seed)
    for _ in range(n):
        x, y = r.randint(1, 13), r.randint(1, 13)
        for dx in range(size):
            for dy in range(size):
                if r.random() < 0.8:
                    img.putpixel((x + dx, y + dy), color + (255,))
    return img


def frame(img, color, inset=0):
    for i in range(inset, 16 - inset):
        for (x, y) in [(i, inset), (i, 15 - inset), (inset, i), (15 - inset, i)]:
            img.putpixel((x, y), color + (255,))
    return img


def rect(img, x0, y0, x1, y1, color):
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            img.putpixel((x, y), color + (255,))
    return img


def gen_blocks():
    B = {}
    B["uranium_ore"] = specks(noise_tile((125, 125, 125), seed=1), (90, 230, 80), 5, 2)
    B["deepslate_uranium_ore"] = specks(noise_tile((72, 72, 78), seed=3), (90, 230, 80), 5, 4)
    side = noise_tile((22, 16, 32), var=8, seed=5)
    for y in range(16):
        for x in range(16):
            if (x + y) % 7 == 0 and random.Random(x * 31 + y).random() < 0.6:
                side.putpixel((x, y), (70, 40, 110, 255))
    rect(side, 6, 5, 9, 10, (200, 30, 30))
    rect(side, 7, 6, 8, 9, (255, 120, 90))
    B["beacon_side"] = side
    top = noise_tile((22, 16, 32), var=8, seed=6)
    rect(top, 5, 5, 10, 10, (160, 20, 20))
    rect(top, 7, 7, 8, 8, (255, 170, 120))
    B["beacon_top"] = top
    ms = frame(noise_tile((120, 124, 130), var=6, seed=7), (60, 62, 68))
    for p in [(2, 2), (13, 2), (2, 13), (13, 13)]:
        ms.putpixel(p, (200, 200, 210, 255))
    B["machine_side"] = ms

    def front(accent, pattern, seed):
        img = frame(noise_tile((105, 108, 115), var=5, seed=seed), (50, 52, 58))
        rect(img, 3, 3, 12, 12, (40, 40, 44))
        pattern(img, accent)
        return img

    B["crusher_front"] = front((200, 150, 40), lambda i, a: [rect(i, 4, 4 + 3 * k, 11, 5 + 3 * k, a) for k in range(3)], 8)
    B["crusher_top"] = front((90, 90, 95), lambda i, a: rect(i, 5, 5, 10, 10, a), 9)
    B["centrifuge_front"] = front((90, 230, 80), lambda i, a: (rect(i, 5, 5, 10, 10, a), rect(i, 7, 7, 8, 8, (30, 30, 30))), 10)
    B["centrifuge_top"] = front((90, 230, 80), lambda i, a: [i.putpixel((x, y), a + (255,)) for x in range(4, 12) for y in range(4, 12) if 6 <= ((x - 7.5) ** 2 + (y - 7.5) ** 2) ** 0.5 * 2 <= 8], 11)
    B["still_front"] = front((230, 130, 40), lambda i, a: (rect(i, 5, 6, 10, 11, (190, 110, 60)), rect(i, 6, 9, 9, 10, a)), 12)
    B["still_top"] = front((190, 110, 60), lambda i, a: rect(i, 6, 6, 9, 9, a), 13)
    B["bombbay_front"] = front((230, 205, 60), lambda i, a: [rect(i, 3 + k * 2, 3, 3 + k * 2, 12, a if k % 2 == 0 else (30, 30, 30)) for k in range(5)], 14)
    B["bombbay_top"] = front((230, 205, 60), lambda i, a: (rect(i, 4, 4, 11, 11, a), rect(i, 6, 6, 9, 9, (30, 30, 30))), 15)
    B["refinery_side"] = frame(specks(noise_tile((75, 78, 82), var=8, seed=16), (150, 30, 30), 3, 17), (35, 35, 38))
    B["refinery_top"] = rect(frame(noise_tile((75, 78, 82), var=8, seed=18), (35, 35, 38)), 5, 5, 10, 10, (90, 230, 80))
    rs = frame(noise_tile((150, 155, 160), var=6, seed=19), (70, 70, 75))
    rect(rs, 7, 2, 8, 13, (70, 70, 75))
    B["radar_side"] = rs
    rt = noise_tile((40, 60, 40), var=4, seed=20)
    for y in range(16):
        for x in range(16):
            d = ((x - 7.5) ** 2 + (y - 7.5) ** 2) ** 0.5
            if abs(d - 3) < 0.6 or abs(d - 6) < 0.6:
                rt.putpixel((x, y), (90, 230, 80, 255))
            if abs(x - y) < 0.7 and x > 7:
                rt.putpixel((x, y), (180, 255, 160, 255))
    B["radar_top"] = rt
    # Flags: fictional insignia only.
    fl = noise_tile((95, 95, 100), var=4, seed=21)
    for y in range(4, 12):
        for x in range(4, 12):
            if abs((x - 7.5)) + abs(y - 9) < 4.2 and y >= abs(x - 7.5) + 4:
                fl.putpixel((x, y), (150, 30, 30, 255))
    frame(fl, (40, 40, 44))
    B["flag_legion"] = fl
    fa = noise_tile((50, 80, 170), var=4, seed=22)
    for y in range(16):
        for x in range(16):
            d = ((x - 7.5) ** 2 + (y - 7.5) ** 2) ** 0.5
            if d < 4.5:
                fa.putpixel((x, y), (235, 235, 235, 255))
            if d < 2.5:
                fa.putpixel((x, y), (190, 40, 40, 255))
    frame(fa, (30, 40, 90))
    B["flag_allied"] = fa
    wood = noise_tile((110, 75, 40), var=8, seed=23)
    for y in (0, 15):
        for x in range(16):
            wood.putpixel((x, y), (70, 45, 25, 255))
    B["rack_side"] = wood
    full = wood.copy()
    for k in range(3):
        x = 3 + k * 4
        rect(full, x, 2, x + 1, 13, (50, 50, 55))
        rect(full, x, 9, x + 1, 13, (130, 90, 50))
    B["rack_full"] = full
    empty = wood.copy()
    for k in range(3):
        x = 3 + k * 4
        rect(empty, x, 2, x + 1, 2, (50, 50, 55))
        rect(empty, x, 13, x + 1, 13, (50, 50, 55))
    B["rack_empty"] = empty
    ct = frame(noise_tile((50, 70, 50), var=4, seed=24), (30, 30, 30))
    for y in range(3, 13):
        for x in range(3, 13):
            if (x * 3 + y * 5) % 7 == 0:
                ct.putpixel((x, y), (120, 220, 120, 255))
    B["console_top"] = ct
    B["console_front"] = rect(rect(frame(noise_tile((105, 108, 115), var=5, seed=25), (50, 52, 58)), 3, 3, 12, 8, (30, 60, 30)), 4, 10, 11, 11, (200, 40, 40))
    B["hangar_front"] = rect(rect(frame(noise_tile((105, 108, 115), var=5, seed=26), (50, 52, 58)), 3, 3, 12, 8, (30, 30, 70)), 4, 10, 11, 11, (230, 200, 50))
    pt = noise_tile((60, 60, 62), var=5, seed=27)
    for y in range(16):
        for x in range(16):
            if (x + y) % 6 < 3 and (x < 2 or x > 13 or y < 2 or y > 13):
                pt.putpixel((x, y), (230, 200, 40, 255))
    rect(pt, 6, 4, 9, 11, (230, 200, 40))
    B["pad_top"] = pt
    B["pad_side"] = noise_tile((60, 60, 62), var=5, seed=28)
    sat = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    rect(sat, 0, 0, 15, 15, (120, 105, 70))
    rect(sat, 0, 6, 15, 8, (90, 60, 35))
    rect(sat, 6, 2, 9, 4, (200, 30, 30))
    B["satchel"] = sat
    nf = frame(noise_tile((40, 30, 30), var=6, seed=29), (150, 30, 30))
    rect(nf, 5, 5, 10, 10, (230, 205, 60))
    rect(nf, 7, 7, 8, 8, (20, 20, 20))
    B["nukefac_side"] = nf
    # Placed atomic bomb: hazard stripes with a radiation trefoil
    import math
    def trefoil(img):
        for y in range(16):
            for x in range(16):
                dx, dy = x - 7.5, y - 7.5
                r = math.hypot(dx, dy)
                ang = (math.degrees(math.atan2(dy, dx)) + 90) % 120
                if r < 1.6 or (2.6 <= r <= 6.2 and ang < 60):
                    img.putpixel((x, y), (20, 20, 20, 255))
        return img
    ns = Image.new("RGBA", (16, 16))
    for y in range(16):
        for x in range(16):
            ns.putpixel((x, y), (235, 200, 40, 255) if ((x + y) // 3) % 2 == 0 or 3 <= y <= 12 else (25, 25, 25, 255))
    B["nuke_block_side"] = trefoil(frame(ns, (60, 60, 60)))
    B["nuke_block_top"] = trefoil(frame(rect(Image.new("RGBA", (16, 16)), 0, 0, 15, 15, (235, 200, 40)), (60, 60, 60)))
    B["nukefac_top"] = rect(frame(noise_tile((40, 30, 30), var=6, seed=30), (150, 30, 30)), 3, 3, 12, 12, (230, 205, 60))
    sb = noise_tile((190, 170, 120), var=10, seed=31)
    for y in (4, 5, 10, 11):
        for x in range(16):
            sb.putpixel((x, y), (140, 120, 80, 255))
    B["sandbags"] = sb
    for k, img in B.items():
        save(img, "blocks", f"{k}.png")


# ---------------------------------------------------------------------------
# Humanoid skins (geometry.ww2.humanoid uses the 64x64 player layout)
# ---------------------------------------------------------------------------
def box_faces(u, v, w, h, d):
    return {
        "top": (u + d, v, w, d), "bottom": (u + d + w, v, w, d),
        "right": (u, v + d, d, h), "front": (u + d, v + d, w, h),
        "left": (u + d + w, v + d, d, h), "back": (u + 2 * d + w, v + d, w, h),
    }


def fill(img, area, color, var=8, seed=0):
    x0, y0, w, h = area
    r = random.Random(seed)
    for y in range(y0, y0 + h):
        for x in range(x0, x0 + w):
            d = r.randint(-var, var)
            img.putpixel((x, y), tuple(max(0, min(255, c + d)) for c in color) + (255,))


def fill_box(img, u, v, w, h, d, color, seed=0):
    for area in box_faces(u, v, w, h, d).values():
        fill(img, area, color, seed=seed)


def humanoid(uniform, trousers, helmet, boots, skin=(205, 160, 125), helmet_style="round", accent=None,
             emblem=None, cap=False, armband=None):
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    # head
    fill_box(img, 0, 0, 8, 8, 8, skin, 1)
    f = box_faces(0, 0, 8, 8, 8)["front"]
    x0, y0 = f[0], f[1]
    for (x, y) in [(1, 4), (2, 4), (5, 4), (6, 4)]:
        img.putpixel((x0 + x, y0 + y), (255, 255, 255, 255))
    img.putpixel((x0 + 2, y0 + 4), (40, 40, 60, 255))
    img.putpixel((x0 + 5, y0 + 4), (40, 40, 60, 255))
    rect(img, x0 + 3, y0 + 6, x0 + 4, y0 + 6, (150, 100, 80))
    # hair line
    for face in ("front", "left", "right", "back"):
        a = box_faces(0, 0, 8, 8, 8)[face]
        rect(img, a[0], a[1], a[0] + a[2] - 1, a[1] + 1, (70, 50, 35))
    # helmet on hat layer (32,0)
    hat = box_faces(32, 0, 8, 8, 8)
    fill(img, hat["top"], helmet, seed=2)
    for face in ("front", "left", "right", "back"):
        a = hat[face]
        rows = 3 if helmet_style == "round" else 2
        if helmet_style == "deep":  # coal-scuttle-ish silhouette: deeper at back/sides
            rows = 3 if face == "front" else 5
        fill(img, (a[0], a[1], a[2], rows), helmet, seed=3)
        if cap:
            rect(img, a[0], a[1] + rows, a[0] + a[2] - 1, a[1] + rows, (30, 30, 30))
    if accent:  # e.g. miner lamp
        a = hat["front"]
        rect(img, a[0] + 3, a[1] + 1, a[0] + 4, a[1] + 1, accent)
    # body
    fill_box(img, 16, 16, 8, 12, 4, uniform, 4)
    bf = box_faces(16, 16, 8, 12, 4)
    a = bf["front"]
    rect(img, a[0], a[1] + 8, a[0] + 7, a[1] + 8, (40, 30, 20))  # belt
    rect(img, a[0] + 3, a[1] + 8, a[0] + 4, a[1] + 8, (180, 160, 80))
    for k in range(4):
        img.putpixel((a[0] + 3 + (k % 2), a[1] + 2 + k * 2), (40, 40, 40, 255))  # buttons
    if emblem:  # fictional chevron on chest/arm
        rect(img, a[0] + 1, a[1] + 2, a[0] + 2, a[1] + 2, emblem)
        img.putpixel((a[0] + 1, a[1] + 3), emblem + (255,))
    # arms
    for (u, v) in [(40, 16), (32, 48)]:
        fill_box(img, u, v, 4, 12, 4, uniform, 5)
        faces = box_faces(u, v, 4, 12, 4)
        for face in ("front", "left", "right", "back"):
            ar = faces[face]
            rect(img, ar[0], ar[1] + 10, ar[0] + ar[2] - 1, ar[1] + 11, skin)
        fill(img, faces["bottom"], skin, seed=6)
    if armband:
        for face in ("front", "left", "right", "back"):
            ar = box_faces(32, 48, 4, 12, 4)[face]
            rect(img, ar[0], ar[1] + 2, ar[0] + ar[2] - 1, ar[1] + 4, (240, 240, 240))
        ar = box_faces(32, 48, 4, 12, 4)["left"]
        rect(img, ar[0] + 1, ar[1] + 3, ar[0] + 2, ar[1] + 3, armband)
        ar = box_faces(32, 48, 4, 12, 4)["front"]
        rect(img, ar[0] + 1, ar[1] + 3, ar[0] + 2, ar[1] + 3, armband)
    # legs
    for (u, v) in [(0, 16), (16, 48)]:
        fill_box(img, u, v, 4, 12, 4, trousers, 7)
        faces = box_faces(u, v, 4, 12, 4)
        for face in ("front", "left", "right", "back"):
            ar = faces[face]
            rect(img, ar[0], ar[1] + 8, ar[0] + ar[2] - 1, ar[1] + 11, boots)
        fill(img, faces["bottom"], boots, seed=8)
    return img


def gen_entities():
    legion_grey = (105, 110, 108)
    legion_red = (150, 30, 30)
    skins = {
        "legion_rifleman": humanoid(legion_grey, (90, 94, 92), (70, 74, 72), (30, 30, 30), helmet_style="deep",
                                    emblem=legion_red),
        "legion_officer": humanoid((80, 84, 86), (60, 62, 64), (60, 60, 64), (15, 15, 15), helmet_style="round",
                                   emblem=legion_red, cap=True),
        "legion_gunner": humanoid((95, 100, 92), (85, 90, 84), (60, 64, 60), (30, 30, 30), helmet_style="deep",
                                  emblem=legion_red),
        "legion_miner": humanoid((110, 90, 60), (90, 75, 50), (200, 170, 40), (50, 35, 20), helmet_style="round",
                                 accent=(255, 250, 200)),
        "ally_rifleman": humanoid((110, 112, 60), (100, 95, 60), (85, 95, 50), (70, 45, 25), helmet_style="round"),
        "ally_gunner": humanoid((95, 100, 55), (90, 85, 55), (70, 80, 45), (70, 45, 25), helmet_style="round",
                                emblem=(230, 200, 60)),
        "ally_medic": humanoid((110, 112, 60), (100, 95, 60), (200, 200, 200), (70, 45, 25), helmet_style="round",
                               armband=(200, 30, 30)),
    }
    for k, img in skins.items():
        save(img, "entity", "ww2", f"{k}.png")

    # Flat-color palettes for vehicles/turrets (per-face UVs point at 4x4 cells).
    def palette(colors):
        img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
        for i, c in enumerate(colors):
            x, y = (i % 8) * 4, (i // 8) * 4
            rect(img, x, y, x + 3, y + 3, c)
        return img

    # index: 0 body 1 dark 2 metal 3 glass 4 insignia-a 5 insignia-b 6 accent 7 black
    # 8 wood 9 sand 10 tire 11 red 12 yellow 13 white 14 green 15 blue
    common = [(40, 40, 40), (200, 150, 90), (190, 170, 120), (30, 30, 30), (180, 40, 40), (230, 200, 60),
              (235, 235, 235), (60, 160, 60), (60, 90, 190)]
    pal_allied = [(98, 110, 62), (60, 68, 40), (130, 132, 138), (150, 200, 230), (60, 80, 170), (235, 235, 235),
                  (200, 40, 40), (25, 25, 25)] + common[1:]
    pal_legion = [(110, 114, 118), (70, 72, 76), (130, 132, 138), (150, 200, 230), (150, 30, 30), (40, 40, 40),
                  (200, 200, 200), (25, 25, 25)] + common[1:]
    pal_nuke = [(60, 60, 64), (30, 30, 34), (130, 132, 138), (230, 80, 60), (230, 205, 60), (30, 30, 30),
                (230, 205, 60), (25, 25, 25)] + common[1:]
    save(palette(pal_allied), "entity", "ww2", "palette_allied.png")
    save(palette(pal_legion), "entity", "ww2", "palette_legion.png")
    save(palette(pal_nuke), "entity", "ww2", "palette_nuke.png")

    # Map marker icons (16x16)
    def icon(draw):
        img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        draw(img)
        return img

    def disc(img, c, r=5.5, cx=7.5, cy=7.5):
        for y in range(16):
            for x in range(16):
                d = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
                if d <= r:
                    img.putpixel((x, y), (c if d < r - 1.2 else (20, 20, 20)) + (255,))

    def ring(img, c):
        for y in range(16):
            for x in range(16):
                d = ((x - 7.5) ** 2 + (y - 7.5) ** 2) ** 0.5
                if 5.6 <= d <= 7.4:
                    img.putpixel((x, y), c + (255,))
        disc(img, c, 1.6)

    def arrow(img, c):  # points toward -Z (north / top of texture) = forward in model space
        for y in range(2, 14):
            half = (y - 2) * 0.5
            for x in range(16):
                if abs(x - 7.5) <= half and not (y > 10 and abs(x - 7.5) < (y - 10) * 1.5):
                    img.putpixel((x, y), c + (255,))
        for y in range(2, 14):
            for x in range(16):
                if img.getpixel((x, y))[3] and any(
                        not (0 <= x + dx < 16 and 0 <= y + dy < 16) or img.getpixel((x + dx, y + dy))[3] == 0
                        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]):
                    img.putpixel((x, y), (15, 15, 15, 255))

    def flag(img, c):
        rect(img, 3, 1, 4, 14, (40, 30, 20))
        rect(img, 5, 2, 13, 8, c)
        rect(img, 2, 14, 6, 14, (40, 30, 20))

    def star(img, c):
        import math
        pts = []
        for i in range(10):
            ang = math.pi / 2 + i * math.pi / 5
            rr = 7.4 if i % 2 == 0 else 3.2
            pts.append((7.5 + rr * math.cos(ang), 7.5 - rr * math.sin(ang)))
        for y in range(16):
            for x in range(16):
                px, py = x + 0.5, y + 0.5
                inside = False
                j = len(pts) - 1
                for i in range(len(pts)):
                    xi, yi = pts[i]
                    xj, yj = pts[j]
                    if (yi > py) != (yj > py) and px < (xj - xi) * (py - yi) / (yj - yi) + xi:
                        inside = not inside
                    j = i
                if inside:
                    img.putpixel((x, y), c + (255,))

    def plane(img, c):
        rect(img, 7, 1, 8, 14, c)
        rect(img, 1, 5, 14, 7, c)
        rect(img, 4, 12, 11, 13, c)
        img.putpixel((7, 0), (20, 20, 20, 255))
        img.putpixel((8, 0), (20, 20, 20, 255))

    def nukeplane(img, _c):
        plane(img, (230, 205, 60))
        rect(img, 6, 6, 9, 9, (200, 30, 30))

    blue, red, grey = (70, 120, 235), (215, 45, 45), (150, 150, 150)
    icons = {
        "player": icon(lambda i: arrow(i, blue)),
        "squad": icon(lambda i: disc(i, blue, 4.5)),
        "raid": icon(lambda i: disc(i, red, 5.5)),
        "outpost_enemy": icon(lambda i: flag(i, red)),
        "outpost_allied": icon(lambda i: flag(i, blue)),
        "outpost_known": icon(lambda i: flag(i, grey)),
        "capital": icon(lambda i: star(i, red)),
        "plane_allied": icon(lambda i: plane(i, blue)),
        "plane_enemy": icon(lambda i: plane(i, red)),
        "radar_allied": icon(lambda i: ring(i, blue)),
        "radar_enemy": icon(lambda i: ring(i, red)),
        "nuke_bomber": icon(lambda i: nukeplane(i, None)),
        "compound": icon(lambda i: star(i, blue)),
    }
    for k, img in icons.items():
        save(img, "entity", "ww2", "markers", f"{k}.png")

    # Projectiles
    save(palette(pal_allied), "entity", "ww2", "projectiles.png")

    # Hazmat armor layers (legacy 64x32 armor layout)
    for layer in (1, 2):
        img = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
        hz = (225, 200, 45)
        if layer == 1:
            fill_box(img, 0, 0, 8, 8, 8, hz, 9)  # head
            a = box_faces(0, 0, 8, 8, 8)["front"]
            rect(img, a[0] + 1, a[1] + 2, a[0] + 6, a[1] + 5, (150, 205, 235))
            fill_box(img, 16, 16, 8, 12, 4, hz, 10)  # body
            fill_box(img, 40, 16, 4, 12, 4, hz, 11)  # arm
            fill_box(img, 0, 16, 4, 12, 4, (60, 60, 60), 12)  # boots (legs area on layer1)
        else:
            fill_box(img, 16, 16, 8, 12, 4, (200, 175, 35), 13)
            fill_box(img, 0, 16, 4, 12, 4, hz, 14)
        save(img, "models", "armor", f"hazmat_layer_{layer}.png")


def gen_icons():
    big = Image.new("RGBA", (128, 128), (40, 44, 36, 255))
    for (name, ox, oy) in [("bolt_rifle", 8, 8), ("nuke", 64, 56)]:
        im = Image.open(os.path.join(ROOT, "items", f"{name}.png")).resize((64, 64), Image.NEAREST)
        big.paste(im, (ox, oy), im)
    for pack in ("WW2_BP", "WW2_RP"):
        big.save(os.path.join(ROOT, "..", "..", pack, "pack_icon.png"))


if __name__ == "__main__":
    gen_items()
    gen_icons()
    gen_blocks()
    gen_entities()
    print("textures generated")
