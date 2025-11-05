import cv2, numpy as np, mediapipe as mp, joblib, pathlib, time
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from collections import deque

# ─── Paths ───────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "hierpose_xgboost.pkl"   # you can switch to lightgbm model if you prefer
SCALER_PATH = ROOT / "data/interim/processed/scaler_ml.pkl"
PCA_PATH = ROOT / "data/interim/processed/pca_ml.pkl"
LABELS_PATH = ROOT / "data/interim/processed"   # label encoder was not saved but we’ll use class list manually

# ─── Load models ─────────────────────────────────────────
print("📦 Loading trained model and preprocessing pipeline...")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
pca = joblib.load(PCA_PATH)

# Ensure same class order as training (replace if you used different dataset)
CLASSES = ['brush_hair', 'catch', 'clap', 'climb_stairs', 'golf', 'jump', 'kick_ball',
           'pick', 'pour', 'pullup', 'push', 'run', 'shoot_ball', 'shoot_bow',
           'shoot_gun', 'sit', 'stand', 'swing_baseball', 'throw', 'walk', 'wave']

print(f"🎯 Loaded {len(CLASSES)} action classes.")

# ─── MediaPipe Pose Setup ────────────────────────────────
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.6, min_tracking_confidence=0.6)

# ─── Visualization Colors ────────────────────────────────
COLORS = (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# ─── Helper: Extract Keypoints Vector ────────────────────
def extract_keypoints(results):
    if not results.pose_landmarks:
        return np.zeros(33 * 4)
    data = []
    for lm in results.pose_landmarks.landmark:
        data.extend([lm.x, lm.y, lm.z, lm.visibility])
    return np.array(data)

# ─── Initialize Video Source ─────────────────────────────
video_path = input("🎬 Enter path to video (leave empty for webcam): ").strip()
if video_path == "":
    cap = cv2.VideoCapture(0)  # webcam
else:
    cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Error: Cannot open video source.")
    exit()

print("✅ Starting visualization... Press 'q' to exit.")
pred_buffer = deque(maxlen=10)  # smooth predictions

# ─── Main Loop ───────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip horizontally for webcam view
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Pose detection
    results = pose.process(rgb)
    keypoints = extract_keypoints(results)

    if np.all(keypoints == 0):
        label = "No Pose Detected"
    else:
        X_scaled = scaler.transform([keypoints[:10000]])  # same feature subset as training
        X_reduced = pca.transform(X_scaled)
        pred = model.predict(X_reduced)[0]
        label = CLASSES[pred] if pred < len(CLASSES) else "Unknown"
        pred_buffer.append(label)
        # Smooth predictions
        label = max(set(pred_buffer), key=pred_buffer.count)

    # ─── Draw Pose & Label ───────────────────────────────
    if results.pose_landmarks:
        mp.solutions.drawing_utils.draw_landmarks(
            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(color=(0, 0, 255), thickness=2)
        )

    cv2.putText(frame, f"Action: {label}", (30, 60), FONT, 1.0, (0, 255, 255), 2)
    cv2.imshow("HierPose - Action Visualization", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
pose.close()
cv2.destroyAllWindows()
print("🛑 Visualization stopped.")
