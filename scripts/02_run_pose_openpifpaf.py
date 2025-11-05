import cv2, mediapipe as mp, json, pathlib
from tqdm import tqdm

ROOT = pathlib.Path(__file__).resolve().parents[1]
FRAMES = ROOT / "data/interim/frames"
POSE_DIR = ROOT / "data/interim/pose_json"
POSE_DIR.mkdir(parents=True, exist_ok=True)

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, model_complexity=1, enable_segmentation=False)

images = list(FRAMES.rglob("*.png")) + list(FRAMES.rglob("*.jpg"))
print(f"Found {len(images)} frames for MediaPipe pose extraction.")

for img_path in tqdm(images, desc="Extracting poses"):
    out_json = POSE_DIR / (img_path.stem + ".json")
    if out_json.exists():
        continue
    img = cv2.imread(str(img_path))
    if img is None:
        continue
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)
    keypoints = []
    if res.pose_landmarks:
        for lm in res.pose_landmarks.landmark:
            keypoints.append([lm.x, lm.y, lm.z, lm.visibility])
    with open(out_json, "w") as f:
        json.dump({"keypoints": keypoints}, f)

print("✅ MediaPipe pose JSONs saved to data/interim/pose_json/")
