import json
import pathlib
from tqdm import tqdm

POSE_JSON_DIR = pathlib.Path("data/interim/pose_json")
OUT_PATH = pathlib.Path("data/interim/packed/jhmdb_packed.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

all_data = []
json_files = list(POSE_JSON_DIR.rglob("*.json"))
print(f"Found {len(json_files)} JSON files across all action folders.")

for json_path in tqdm(json_files, desc="Packing keypoints"):
    try:
        with open(json_path, "r") as f:
            data = json.load(f)

        # skip empty or invalid files
        if not data or "keypoints" not in data or len(data["keypoints"]) < 10:
            continue

        kps = data["keypoints"]
        if isinstance(kps[0], (int, float)):  # convert flat list → (N, 3)
            kps = [kps[i:i + 3] for i in range(0, len(kps), 3)]

        rel_path = json_path.relative_to(POSE_JSON_DIR)
        action_name = rel_path.parts[0]  # e.g., "run", "clap", etc.
        all_data.append({"file": str(rel_path), "kps": kps, "action": action_name})
    except Exception as e:
        print(f"⚠️ Error reading {json_path}: {e}")

packed = {"all": all_data}

with open(OUT_PATH, "w") as f:
    json.dump(packed, f)

print(f"✅ Packed {len(all_data)} valid frames into {OUT_PATH}")
