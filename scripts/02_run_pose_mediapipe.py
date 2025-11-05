import cv2
import mediapipe as mp
import json
import pathlib
from tqdm import tqdm
import os

# Define root directories
ROOT = pathlib.Path(__file__).resolve().parents[1]
FRAMES_DIR = ROOT / "data/interim/frames"
POSE_DIR = ROOT / "data/interim/pose_json"
POSE_DIR.mkdir(parents=True, exist_ok=True)

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, model_complexity=1, enable_segmentation=False)

# Recursively list all PNG/JPG images
image_paths = list(FRAMES_DIR.rglob("*.png")) + list(FRAMES_DIR.rglob("*.jpg"))
print(f"Found {len(image_paths)} total frames for pose extraction.")

processed = 0
for img_path in tqdm(image_paths, desc="Extracting poses recursively"):
    # Recreate folder structure in pose_json
    rel_path = img_path.relative_to(FRAMES_DIR)
    out_json = POSE_DIR / rel_path.with_suffix(".json")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # Read the image
    img = cv2.imread(str(img_path))
    if img is None:
        continue

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    keypoints = []
    if result.pose_landmarks:
        for lm in result.pose_landmarks.landmark:
            keypoints.append([lm.x, lm.y, lm.z, lm.visibility])

    # Save results
    with open(out_json, "w") as f:
        json.dump({"keypoints": keypoints}, f)

    processed += 1

print(f"\n✅ MediaPipe pose extraction complete!")
print(f"✅ Processed {processed} frames total.")
print(f"✅ JSONs saved under: {POSE_DIR}")
