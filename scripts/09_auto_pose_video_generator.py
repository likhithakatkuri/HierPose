import cv2
import mediapipe as mp
import numpy as np
import os
import pathlib

# === CONFIG ===
ROOT = pathlib.Path(__file__).resolve().parents[1]
FRAMES = ROOT / "data/interim/frames"
OUTPUT_DIR = ROOT / "data/processed_videos"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5)

# Bright and clear skeleton style
landmark_style = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=4, circle_radius=6)
connection_style = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=3)

# === Find all subfolders with images ===
folders = [p for p in FRAMES.rglob("*") if p.is_dir() and any(p.glob("*.jpg"))]
print(f"📂 Found {len(folders)} folders with frames.")

for folder in folders:
    print(f"\n🎬 Processing: {folder.name}")

    images = sorted(folder.glob("*.jpg"))
    if not images:
        print(f"⚠️ No images found in {folder}")
        continue

    # Read first frame to get size
    first_frame = cv2.imread(str(images[0]))
    if first_frame is None:
        print(f"⚠️ Skipping folder (invalid image): {folder}")
        continue

    h, w, _ = first_frame.shape
    skeleton_width = int(w * 1.2)
    combined_width = w + skeleton_width

    # Prepare output path
    video_name = f"{folder.name}_pose_vis.mp4"
    output_path = OUTPUT_DIR / video_name

    out = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (combined_width, h))

    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        # Create black canvas for skeleton
        skeleton = np.zeros((h, skeleton_width, 3), dtype=np.uint8)

        # Draw skeleton if detected
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                skeleton,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=landmark_style,
                connection_drawing_spec=connection_style
            )

        # Combine both frames
        combined = np.hstack((frame, skeleton))
        out.write(combined)

    out.release()
    print(f"✅ Saved: {output_path}")

print("\n🎉 All videos have been generated successfully!")
print(f"📁 Check them in: {OUTPUT_DIR}")
