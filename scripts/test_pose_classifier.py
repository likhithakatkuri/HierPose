import cv2
import mediapipe as mp
import numpy as np
import pathlib
import os

# === PATH SETUP ===
ROOT = pathlib.Path(__file__).resolve().parents[1]
FRAMES = ROOT / "data/interim/frames"

# === SETUP MEDIAPIPE POSE ===
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# === ASK FOR FOLDER ===
print("📂 Enter folder path relative to 'frames':")
print("Example: climb_stairs/Baddest_Fight_Scenes_EVER!_-_Kill_Bill__Vol___1_-_vs__Crazy_88_s_climb_stairs_f_nm_np1_fr_med_3")
folder = input(">> ").strip()
folder_path = FRAMES / folder

if not folder_path.exists():
    print(f"❌ Folder not found: {folder_path}")
    exit()

# === LOAD FRAMES ===
images = sorted(folder_path.glob("*.jpg"))
if not images:
    print(f"❌ No .jpg frames found in {folder_path}")
    exit()

print(f"✅ Found {len(images)} frames. Generating visualization video...")

# === VIDEO WRITER SETUP ===
sample = cv2.imread(str(images[0]))
h, w, _ = sample.shape
combined_w = w * 2  # side by side
out_path = ROOT / f"{folder_path.name}_pose_visualization.mp4"
out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (combined_w, h))

# === PROCESS EACH FRAME ===
for img_path in images:
    frame = cv2.imread(str(img_path))
    if frame is None:
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    # --- Draw skeleton on black background ---
    skeleton = np.zeros_like(frame)
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            skeleton,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=4),
            connection_drawing_spec=mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
        )

    # --- Combine side by side ---
    combined = np.hstack((frame, skeleton))
    out.write(combined)

    cv2.imshow("HierPose - Pose Visualization", combined)
    if cv2.waitKey(50) & 0xFF == ord('q'):
        break

out.release()
cv2.destroyAllWindows()
print(f"🎬 Saved combined pose visualization video to:\n{out_path}")
