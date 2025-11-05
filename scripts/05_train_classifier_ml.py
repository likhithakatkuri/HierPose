import numpy as np, joblib, glob, pathlib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from collections import Counter
import matplotlib.pyplot as plt, seaborn as sns

# ML models
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

# ─── PATHS ─────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data/interim/processed"

# ─── LOAD SHARDS ───────────────────────────────────────
feature_files = sorted(glob.glob(str(PROC / "features_shard_*.npy")))
label_files = sorted(glob.glob(str(PROC / "labels_shard_*.npy")))

X_parts, y_parts = [], []
for fx, fy in zip(feature_files, label_files):
    print(f"📂 Loading {fx.split('/')[-1]}...")
    X_parts.append(np.load(fx, mmap_mode="r")[:, :10000])  # use 10k features
    y_parts.append(np.load(fy, allow_pickle=True))
X = np.concatenate(X_parts, axis=0)
y = np.concatenate(y_parts, axis=0)
print(f"📦 Loaded: {X.shape}, labels: {y.shape}")

# ─── FILTER LOW-SAMPLE CLASSES ─────────────────────────
counts = Counter(y)
valid_classes = [cls for cls, c in counts.items() if c >= 10]
mask = np.isin(y, valid_classes)
X, y = X[mask], y[mask]
print(f"✅ Filtered dataset: {len(y)} samples, {len(valid_classes)} valid classes")

# ─── NORMALIZE + PCA (128 components) ──────────────────
scaler_file, pca_file = PROC / "scaler_ml.pkl", PROC / "pca_ml.pkl"
if scaler_file.exists() and pca_file.exists():
    scaler = joblib.load(scaler_file)
    pca = joblib.load(pca_file)
    print("📦 Using cached scaler and PCA")
else:
    print("🧠 Fitting scaler + PCA...")
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    pca = PCA(n_components=128, random_state=42).fit(X_scaled)
    joblib.dump(scaler, scaler_file)
    joblib.dump(pca, pca_file)
X_reduced = pca.transform(scaler.transform(X))
print(f"✅ Reduced features: {X_reduced.shape}")

# ─── ENCODE LABELS ─────────────────────────────────────
le = LabelEncoder()
y_enc = le.fit_transform(y)
print(f"🎯 Classes: {list(le.classes_)}")

# ─── SPLIT ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_reduced, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ─── TRAIN ML MODELS ───────────────────────────────────
print("\n🌲 Training LightGBM Classifier...")
lgb = LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=64,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42
)
lgb.fit(X_train, y_train)
lgb_preds = lgb.predict(X_test)

lgb_acc = accuracy_score(y_test, lgb_preds)
lgb_f1 = f1_score(y_test, lgb_preds, average="weighted")
print(f"✅ LightGBM Accuracy: {lgb_acc*100:.2f}% | F1: {lgb_f1*100:.2f}%")

print("\n⚡ Training XGBoost Classifier...")
xgb = XGBClassifier(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=10,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)
xgb.fit(X_train, y_train)
xgb_preds = xgb.predict(X_test)

xgb_acc = accuracy_score(y_test, xgb_preds)
xgb_f1 = f1_score(y_test, xgb_preds, average="weighted")
print(f"✅ XGBoost Accuracy: {xgb_acc*100:.2f}% | F1: {xgb_f1*100:.2f}%")

# ─── CLASSIFICATION REPORTS ────────────────────────────
print("\n📊 LightGBM Report:\n", classification_report(y_test, lgb_preds, target_names=le.classes_))
print("\n📊 XGBoost Report:\n", classification_report(y_test, xgb_preds, target_names=le.classes_))

# ─── CONFUSION MATRIX ──────────────────────────────────
plt.figure(figsize=(10, 8))
sns.heatmap(confusion_matrix(y_test, xgb_preds), cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_, annot=False)
plt.title("XGBoost Confusion Matrix")
plt.xlabel("Predicted"); plt.ylabel("True")
plt.tight_layout()
plt.show()

# ─── FEATURE IMPORTANCE (TOP 20) ───────────────────────
importance = xgb.feature_importances_
plt.figure(figsize=(8, 4))
plt.bar(range(20), sorted(importance, reverse=True)[:20])
plt.title("Top 20 Feature Importances")
plt.show()

# ─── SAVE MODELS ───────────────────────────────────────
joblib.dump(lgb, ROOT / "hierpose_lightgbm.pkl")
joblib.dump(xgb, ROOT / "hierpose_xgboost.pkl")
print("\n💾 Models saved: hierpose_lightgbm.pkl & hierpose_xgboost.pkl ✅")
