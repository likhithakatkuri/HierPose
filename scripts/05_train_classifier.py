import numpy as np, torch, torch.nn as nn, torch.optim as optim
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt, seaborn as sns, joblib, glob, pathlib
from collections import Counter
from tqdm import tqdm

# ─── PATHS ─────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data/interim/processed"

# ─── GPU DEVICE ────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using device: {device}")

# ─── MODEL DEFINITION ─────────────────────────────────
class HierPoseNet(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        return self.model(x)

# ─── TRAINING CONFIG ───────────────────────────────────
epochs = 8
batch_size = 128
lr = 3e-4

# ─── LOAD SCALER & PCA OR TRAIN THEM ───────────────────
scaler_file, pca_file = PROC / "scaler.pkl", PROC / "pca.pkl"
if scaler_file.exists() and pca_file.exists():
    scaler = joblib.load(scaler_file)
    pca = joblib.load(pca_file)
    print("📦 Using cached scaler and PCA.")
else:
    print("⚙️ Fitting scaler and PCA using first shard...")
    first_feat = np.load(PROC / "features_shard_000.npy", mmap_mode="r")[:, :5000]
    scaler = StandardScaler().fit(first_feat)
    pca = PCA(n_components=64, random_state=42).fit(scaler.transform(first_feat))
    joblib.dump(scaler, scaler_file)
    joblib.dump(pca, pca_file)
    print("✅ Cached scaler and PCA for future use!")

# ─── LOAD ALL LABELS FIRST ─────────────────────────────
label_files = sorted(glob.glob(str(PROC / "labels_shard_*.npy")))
y_all = np.concatenate([np.load(f, allow_pickle=True) for f in label_files], axis=0)
valid_classes = [cls for cls, c in Counter(y_all).items() if c >= 2]
le = LabelEncoder().fit(valid_classes)
num_classes = len(le.classes_)
print(f"🎯 Detected {num_classes} valid classes: {list(le.classes_)}")

# ─── CREATE MODEL ───────────────────────────────────────
model = HierPoseNet(64, num_classes).to(device)
optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()

# ─── TRAIN IN SHARDS ────────────────────────────────────
feature_files = sorted(glob.glob(str(PROC / "features_shard_*.npy")))
train_losses, test_accs = [], []

plt.ion()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.set_title("Loss Curve"); ax2.set_title("Accuracy Curve")

for epoch in range(epochs):
    total_loss, total_samples = 0, 0
    print(f"\n🧠 Epoch {epoch+1}/{epochs}")

    for fx, fy in zip(feature_files, label_files):
        print(f"📂 Processing {fx.split('/')[-1]} ...")
        X = np.load(fx, mmap_mode="r")[:, :5000]
        y = np.load(fy, allow_pickle=True)
        mask = np.isin(y, valid_classes)
        X, y = X[mask], y[mask]
        if len(y) == 0: continue

        X_scaled = scaler.transform(X)
        X_reduced = pca.transform(X_scaled)
        y_enc = le.transform(y)

        X_t = torch.tensor(X_reduced, dtype=torch.float32, device=device)
        y_t = torch.tensor(y_enc, dtype=torch.long, device=device)

        # Mini-batch training
        model.train()
        perm = torch.randperm(len(X_t))
        for i in range(0, len(X_t), batch_size):
            idx = perm[i:i+batch_size]
            xb, yb = X_t[idx], y_t[idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_samples += len(yb)

    avg_loss = total_loss / total_samples
    train_losses.append(avg_loss)

    # Evaluate on a small random validation subset
    val_idx = np.random.choice(len(X_t), min(1000, len(X_t)), replace=False)
    with torch.no_grad():
        preds = model(X_t[val_idx]).argmax(dim=1).cpu().numpy()
    acc = accuracy_score(y_t[val_idx].cpu().numpy(), preds)
    test_accs.append(acc)

    ax1.cla(); ax2.cla()
    ax1.plot(train_losses, label="Loss", color="red")
    ax2.plot(np.array(test_accs)*100, label="Acc", color="blue")
    ax1.legend(); ax2.legend()
    plt.pause(0.01)

    print(f"Epoch {epoch+1}/{epochs} — Loss: {avg_loss:.6f} — Val Acc: {acc*100:.2f}%")

plt.ioff()

# ─── SAVE MODEL ─────────────────────────────────────────
torch.save(model.state_dict(), ROOT / "hierpose_final.pth")
print("\n✅ Training complete — Model saved as hierpose_final.pth")
