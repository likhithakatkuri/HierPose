import cv2
import mediapipe as mp
import numpy as np
import os
import joblib
import torch
import pathlib
import warnings

# === Suppress sklearn feature name warnings ===
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# === PATH CONFIG ===
ROOT = pathlib.Path(__file__).resolve().parents[1]
FRAMES = ROOT / "data/interim/frames"
OUTPUT_DIR = ROOT / "data/processed_videos"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# === MODEL LOADING ===
lightgbm_path = ROOT / "hierpose_lightgbm.pkl"
torch_model_path = ROOT / "hierpose_final.pth"

model = None
is_torch = False

if lightgbm_path.exists():
    model = joblib.load(lightgbm_path)
    print("✅ Loaded LightGBM model.")
elif torch_model_path.exists():
    model = torch.load(torch_model_path, map_location="cpu")
    model.eval()
    is_torch = True
    print("✅ Loaded PyTorch model.")
else:
    raise FileNotFoundError("❌ No trained model found. Ensure hierpose_lightgbm.pkl or hierpose_final.pth exists.")

# === CLASS LABEL MAP ===
label_map = {
    0: "Brush Hair", 1: "Catch", 2: "Clap", 3: "Climb Stairs", 4: "Golf", 5: "Jump",
    6: "Kick Ball", 7: "Pick", 8: "Pour", 9: "Pullup", 10: "Push", 11: "Run",
    12: "Shoot Ball", 13: "Shoot Bow", 14: "Sit", 15: "Stand", 16: "Swing Baseball",
    17: "Throw", 18: "Turn", 19: "Walk", 20: "Wave"
}

# === MEDIAPIPE POSE SETUP ===
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5)

# === Rainbow color gradient for skeleton ===
def rainbow_color(i, total):
    """Returns a rainbow color (BGR) based on index i out of total."""
    hue = int(255 * i / total)
    return tuple(int(c) for c in cv2.applyColorMap(np.uint8([[hue]]), cv2.COLORMAP_RAINBOW)[0][0])

# === Drawing specifications ===
landmark_style = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
connection_style = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)

# === Extract 3D keypoints ===
def extract_keypoints(results):
    if not results.pose_landmarks:
        return np.zeros(33 * 4)
    keypoints = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark]).flatten()
    return keypoints

# === Find frame folders ===
folders = [p for p in FRAMES.rglob("*") if p.is_dir() and any(p.glob("*.jpg"))]
print(f"📂 Found {len(folders)} folders with frames.")

np.random.seed(42)
label_colors = {k: tuple(np.random.randint(0, 255, 3).tolist()) for k in label_map.keys()}

for folder in folders:
    print(f"\n🎬 Processing: {folder.name}")

    images = sorted(folder.glob("*.jpg"))
    if not images:
        continue

    first_frame = cv2.imread(str(images[0]))
    if first_frame is None:
        continue

    h, w, _ = first_frame.shape
    skeleton_width = int(w * 1.2)
    combined_width = w + skeleton_width

    video_name = f"{folder.name}_pose_labelled.mp4"
    output_path = OUTPUT_DIR / video_name
    out = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (combined_width, h))

    # === STEP 1: Extract all keypoints ===
    all_keypoints = []
    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)
        keypoints = extract_keypoints(results).reshape(1, -1)
        all_keypoints.append(keypoints)

    # === STEP 2: Batch Predict for speed ===
    labels, confs = [], []
    if model is not None and len(all_keypoints) > 0:
        X = np.vstack(all_keypoints)

        if not is_torch:
            n_expected = model.n_features_in_
            if X.shape[1] < n_expected:
                X = np.pad(X, ((0, 0), (0, n_expected - X.shape[1])))
            elif X.shape[1] > n_expected:
                X = X[:, :n_expected]

            probs = model.predict_proba(X)
            preds = np.argmax(probs, axis=1)
            labels = [label_map.get(p, str(p)) for p in preds]
            confs = [np.max(p) * 100 for p in probs]
        else:
            with torch.no_grad():
                X_tensor = torch.tensor(X, dtype=torch.float32)
                n = model.fc[0].in_features
                if X_tensor.shape[1] < n:
                    X_tensor = torch.nn.functional.pad(X_tensor, (0, n - X_tensor.shape[1]))
                elif X_tensor.shape[1] > n:
                    X_tensor = X_tensor[:, :n]
                preds = torch.nn.functional.softmax(model(X_tensor), dim=1)
                confs = preds.max(dim=1).values.numpy() * 100
                preds = preds.argmax(dim=1).numpy()
                labels = [label_map.get(int(p), str(int(p))) for p in preds]

    # === STEP 3: Generate visualized output ===
    for i, img_path in enumerate(images):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        skeleton = np.zeros((h, skeleton_width, 3), dtype=np.uint8)
        if results.pose_landmarks:
            # Rainbow color skeleton
            for j, conn in enumerate(mp_pose.POSE_CONNECTIONS):
                start = results.pose_landmarks.landmark[conn[0]]
                end = results.pose_landmarks.landmark[conn[1]]
                if start.visibility > 0.4 and end.visibility > 0.4:
                    x1, y1 = int(start.x * skeleton.shape[1]), int(start.y * skeleton.shape[0])
                    x2, y2 = int(end.x * skeleton.shape[1]), int(end.y * skeleton.shape[0])
                    cv2.line(skeleton, (x1, y1), (x2, y2), rainbow_color(j, len(mp_pose.POSE_CONNECTIONS)), 2)

            # Draw smaller rainbow joints
            for j, lm in enumerate(results.pose_landmarks.landmark):
                if lm.visibility > 0.4:
                    x, y = int(lm.x * skeleton.shape[1]), int(lm.y * skeleton.shape[0])
                    cv2.circle(skeleton, (x, y), 2, rainbow_color(j, 33), -1)

        label = labels[i] if i < len(labels) else "Unknown"
        conf = confs[i] if i < len(confs) else None
        color = label_colors.get(list(label_map.keys())[list(label_map.values()).index(label)] if label in label_map.values() else 0, (0, 255, 255))

        text = f"{label.upper()}"
        if conf:
            text += f" ({conf:.1f}%)"
        cv2.rectangle(skeleton, (10, 10), (480, 60), color, -1)
        cv2.putText(skeleton, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3, cv2.LINE_AA)

        combined = np.hstack((frame, skeleton))
        out.write(combined)

    out.release()
    print(f"✅ Saved labeled video: {output_path}")

print("\n🎉 Pose videos with labeled actions generated successfully!")
print(f"📁 Output folder: {OUTPUT_DIR}")
