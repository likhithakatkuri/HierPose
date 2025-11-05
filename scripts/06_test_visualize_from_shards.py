import json, cv2, numpy as np, joblib, pathlib, random, re, os
from tqdm import tqdm
from difflib import get_close_matches

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data/interim/processed"
FRAMES = ROOT / "data/interim/frames"
PACKED = ROOT / "data/interim/packed/jhmdb_packed.json"

# Load model + preproc
xgb = joblib.load(ROOT / "hierpose_xgboost.pkl")
scaler = joblib.load(PROC / "scaler_ml.pkl")
pca = joblib.load(PROC / "pca_ml.pkl")

# Load features
print("📂 Loading shard 000...")
X = np.load(PROC / "features_shard_000.npy")[:, :10000]
y = np.load(PROC / "labels_shard_000.npy", allow_pickle=True)

meta = json.load(open(PACKED))
samples = meta["all"][:len(X)]
print(f"✅ Loaded {len(samples)} samples for visualization")

# Transform
Xr = pca.transform(scaler.transform(X))
preds = xgb.predict(Xr)

def fix_path(bad_path: str) -> pathlib.Path:
    """Convert JSON path → best-guess .jpg path under frames/"""
    path_str = str(bad_path)
    path_str = (
        path_str.replace("pose_json", "frames")
        .replace(".json", ".jpg")
        .replace("immage", "image")
        .replace("mmed", "med")
        .replace("beethooven", "beethoven")
        .replace("beethovven", "beethoven")
        .replace("ggoo", "goo")
        .replace("\\\\", "\\")
    )
    img_path = ROOT / path_str
    if img_path.exists():
        return img_path

    # Try finding closest match
    folder = os.path.dirname(img_path)
    fname = os.path.basename(img_path)
    if os.path.isdir(folder):
        candidates = os.listdir(folder)
        match = get_close_matches(fname, candidates, n=1)
        if match:
            return pathlib.Path(folder) / match[0]
    return img_path  # fallback

idxs = random.sample(range(len(samples)), k=min(50, len(samples)))

for i in tqdm(idxs):
    js_path = pathlib.Path(samples[i]["file"])
    img_path = fix_path(js_path)

    if not img_path.exists():
        print(f"⚠️ Missing image: {img_path}")
        continue

    img = cv2.imread(str(img_path))
    if img is None:
        continue

    true_lbl = str(y[i])
    pred_lbl = str(preds[i])
    color = (0, 255, 0) if true_lbl == pred_lbl else (0, 0, 255)
    cv2.putText(img, f"GT: {true_lbl}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(img, f"PRED: {pred_lbl}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    cv2.imshow("HierPose — Offline Visualization", img)
    if cv2.waitKey(0) & 0xFF in (ord('q'), 27):
        break

cv2.destroyAllWindows()
