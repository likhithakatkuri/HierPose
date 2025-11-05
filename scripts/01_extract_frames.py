import pathlib, shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/JHMDB_rgb"
INTERIM = ROOT / "data/interim/frames"
INTERIM.mkdir(parents=True, exist_ok=True)

# Collect all .png or .jpg images
images = list(RAW.rglob("*.png")) + list(RAW.rglob("*.jpg"))
print(f"Found {len(images)} images.")

for img in images:
    parts = img.parts
    idx = parts.index("JHMDB_rgb")
    cls = parts[idx + 1]            # e.g., 'brush_hair'
    vid = parts[idx + 2]            # e.g., 'April_09_brush_hair_u_nm_np1_ba_goo_0'
    out_dir = INTERIM / cls / vid
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / img.name
    if not dest.exists():
        shutil.copy(img, dest)

print("✅ Copied all RGB frames to data/interim/frames/")
