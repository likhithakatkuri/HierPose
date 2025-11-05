import cv2
import mediapipe as mp
import numpy as np
import os
import joblib
import torch
import pathlib
import warnings
import shutil
from collections import deque

# === Silence sklearn warnings ===
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# === PATH CONFIG ===
ROOT = pathlib.Path(__file__).resolve().parents[1]
FRAMES = ROOT / "data/interim/frames"
OUTPUT_DIR = ROOT / "data/processed_videos"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# === CLEANUP OLD VIDEOS ===
for old in OUTPUT_DIR.glob("*.mp4"):
    try:
        old.unlink()
    except Exception:
        pass
print("🧹 Cleaned previous processed videos.")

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
    raise FileNotFoundError("❌ No trained model found.")

# === CLASS MAP ===
label_map = {
    0: "Brush Hair", 1: "Catch", 2: "Clap", 3: "Climb Stairs", 4: "Golf", 5: "Jump",
    6: "Kick Ball", 7: "Pick", 8: "Pour", 9: "Pullup", 10: "Push", 11: "Run",
    12: "Shoot Ball", 13: "Shoot Bow", 14: "Sit", 15: "Stand", 16: "Swing Baseball",
    17: "Throw", 18: "Turn", 19: "Walk", 20: "Wave"
}

# === Mediapipe ===
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5)

# === Helper functions ===
def rainbow_color(i, total):
    hue = int(255 * i / total)
    return tuple(int(c) for c in cv2.applyColorMap(np.uint8([[hue]]), cv2.COLORMAP_RAINBOW)[0][0])

def extract_keypoints(results):
    if not results.pose_landmarks:
        return np.zeros(33 * 4)
    return np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark]).flatten()

# === Folder Discovery ===
folders = [p for p in FRAMES.rglob("*") if p.is_dir() and any(p.glob("*.jpg"))]
print(f"📂 Found {len(folders)} folders to process.")

np.random.seed(42)
label_colors = {k: tuple(np.random.randint(0, 255, 3).tolist()) for k in label_map.keys()}

# === MAIN PROCESSING LOOP ===
for folder in folders:
    print(f"\n🎬 Processing: {folder.name}")
    images = sorted(folder.glob("*.jpg"))
    if not images:
        continue

    first = cv2.imread(str(images[0]))
    if first is None:
        continue
    h, w, _ = first.shape
    skel_w = int(w * 1.2)
    combined_w = w + skel_w

    out_path = OUTPUT_DIR / f"{folder.name}_pose_labelled.mp4"
    out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (combined_w, h))

    # --- Extract keypoints ---
    X = []
    for p in images:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        X.append(extract_keypoints(res))

    if len(X) == 0:
        continue
    X = np.array(X)

    # --- Predict ---
    if not is_torch:
        n = model.n_features_in_
        if X.shape[1] < n:
            X = np.pad(X, ((0, 0), (0, n - X.shape[1])))
        elif X.shape[1] > n:
            X = X[:, :n]
        probs = model.predict_proba(X)
    else:
        with torch.no_grad():
            Xt = torch.tensor(X, dtype=torch.float32)
            n = model.fc[0].in_features
            if Xt.shape[1] < n:
                Xt = torch.nn.functional.pad(Xt, (0, n - Xt.shape[1]))
            elif Xt.shape[1] > n:
                Xt = Xt[:, :n]
            probs = torch.nn.functional.softmax(model(Xt), dim=1).numpy()

    # --- Smooth window ---
    window = 5
    avg_probs = np.copy(probs)
    for i in range(len(probs)):
        start = max(0, i - window // 2)
        end = min(len(probs), i + window // 2)
        avg_probs[i] = np.mean(probs[start:end], axis=0)

    # --- Compose multi-labels ---
    preds = np.argmax(avg_probs, axis=1)
    confs = np.max(avg_probs, axis=1) * 100

    for i, p in enumerate(images):
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        skel = np.zeros((h, skel_w, 3), dtype=np.uint8)

        if res.pose_landmarks:
            # Draw connections
            for j, conn in enumerate(mp_pose.POSE_CONNECTIONS):
                s = res.pose_landmarks.landmark[conn[0]]
                e = res.pose_landmarks.landmark[conn[1]]
                if s.visibility > 0.4 and e.visibility > 0.4:
                    x1, y1 = int(s.x * skel.shape[1]), int(s.y * skel.shape[0])
                    x2, y2 = int(e.x * skel.shape[1]), int(e.y * skel.shape[0])
                    cv2.line(skel, (x1, y1), (x2, y2), rainbow_color(j, len(mp_pose.POSE_CONNECTIONS)), 2)
            # Draw smaller joints
            for j, lm in enumerate(res.pose_landmarks.landmark):
                if lm.visibility > 0.4:
                    x, y = int(lm.x * skel.shape[1]), int(lm.y * skel.shape[0])
                    cv2.circle(skel, (x, y), 2, rainbow_color(j, 33), -1)

        # --- Multi-action labels ---
        probs_i = avg_probs[i]
        top_idx = np.argsort(probs_i)[::-1][:3]
        strong = [(label_map[k], probs_i[k] * 100) for k in top_idx if probs_i[k] > 0.25]

        if len(strong) == 0:
            label_text = "Unknown"
        else:
            joined = " & ".join([a for a, _ in strong])
            conf_val = np.mean([c for _, c in strong])
            label_text = f"{joined.upper()} ({conf_val:.1f}%)"

        # === Adaptive compact label box ===
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        font_thickness = 2
        color = (0, 255, 255)

        (text_w, text_h), _ = cv2.getTextSize(label_text, font, font_scale, font_thickness)
        padding_x, padding_y = 12, 10
        x1, y1 = 10, 10
        x2 = x1 + text_w + padding_x
        y2 = y1 + text_h + padding_y

        # Keep box within bounds
        x2 = min(x2, skel.shape[1] - 10)
        y2 = min(y2, skel.shape[0] - 10)

        overlay = skel.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        alpha = 0.7
        cv2.addWeighted(overlay, alpha, skel, 1 - alpha, 0, skel)
        cv2.putText(skel, label_text, (x1 + 8, y1 + text_h + 2), font, font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)

        combined = np.hstack((frame, skel))
        out.write(combined)

    out.release()
    print(f"✅ Saved labeled video: {out_path}")

print("\n🎉 All pose videos generated with compact adaptive text boxes!")
print(f"📁 Output folder: {OUTPUT_DIR}")
