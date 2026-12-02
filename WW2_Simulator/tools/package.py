"""Build dist/WW2_Simulator.mcaddon (plus the two .mcpack files)."""
import os
import zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DIST = os.path.join(ROOT, "dist")


def zip_dir(zf, folder, prefix):
    for base, _dirs, files in os.walk(folder):
        for f in files:
            full = os.path.join(base, f)
            zf.write(full, os.path.join(prefix, os.path.relpath(full, folder)))


def main():
    os.makedirs(DIST, exist_ok=True)
    packs = {"WW2_BP": os.path.join(ROOT, "packs", "WW2_BP"), "WW2_RP": os.path.join(ROOT, "packs", "WW2_RP")}
    for name, path in packs.items():
        with zipfile.ZipFile(os.path.join(DIST, f"{name}.mcpack"), "w", zipfile.ZIP_DEFLATED) as zf:
            zip_dir(zf, path, "")
    addon = os.path.join(DIST, "WW2_Simulator.mcaddon")
    with zipfile.ZipFile(addon, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, path in packs.items():
            zip_dir(zf, path, name)
    print(f"wrote {os.path.relpath(addon, ROOT)} ({os.path.getsize(addon) // 1024} KB)")


if __name__ == "__main__":
    main()
