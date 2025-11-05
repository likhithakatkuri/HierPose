import json, torch, numpy as np, pathlib
from tqdm import tqdm

ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKED = ROOT / "data/interim/packed/jhmdb_packed.json"
OUT = ROOT / "data/interim/processed"
OUT.mkdir(parents=True, exist_ok=True)

SHARD_SIZE = 2000  # write every N samples
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🚀 Using device:", device)

data = json.load(open(PACKED, "r"))["all"]
print(f"📦 Loaded {len(data)} pose frames.")

def to_feat(kps_np):
    t = torch.tensor(kps_np[:, :3], device=device)
    t = t - t.mean(dim=0, keepdim=True)
    diffs = t.unsqueeze(1) - t.unsqueeze(0)           # [N,N,3]
    dist = torch.norm(diffs, dim=-1)                  # [N,N]
    normed = torch.nn.functional.normalize(diffs, dim=-1)
    angles = torch.matmul(normed, normed.transpose(1,2))   # [N,N]
    N = t.shape[0]
    iu = torch.triu_indices(N, N, offset=1)
    return torch.cat((dist[iu].flatten(), angles[iu].flatten()), dim=0).cpu().numpy()

shard_idx = 0
start = 0
# resume if shards exist
while (OUT / f"features_shard_{shard_idx:03d}.npy").exists():
    shard_idx += 1
    start += SHARD_SIZE

print(f"Starting at index {start}, next shard {shard_idx:03d}")

X_buf, y_buf = [], []
for i in tqdm(range(start, len(data)), desc="Extracting features"):
    item = data[i]
    kps = np.array(item["kps"], dtype=np.float32)
    if kps.ndim == 1: kps = kps.reshape(-1, 3)
    if kps.shape[0] != 33:  # keep fixed dim for consistent ML features
        continue
    X_buf.append(to_feat(kps))
    y_buf.append(item["action"])

    if len(X_buf) == SHARD_SIZE or i == len(data)-1:
        X_arr = np.stack(X_buf)
        y_arr = np.array(y_buf)
        np.save(OUT / f"features_shard_{shard_idx:03d}.npy", X_arr)
        np.save(OUT / f"labels_shard_{shard_idx:03d}.npy", y_arr)
        print(f"✅ wrote shard {shard_idx:03d}: {X_arr.shape}")
        shard_idx += 1
        X_buf, y_buf = [], []

# merge shards
feat_files = sorted(OUT.glob("features_shard_*.npy"))
lab_files  = sorted(OUT.glob("labels_shard_*.npy"))
X_list = [np.load(f) for f in feat_files]
y_list = [np.load(f) for f in lab_files]
X = np.vstack(X_list) if X_list else np.empty((0,0))
y = np.concatenate(y_list) if y_list else np.empty((0,))
np.save(OUT / "features.npy", X)
np.save(OUT / "labels.npy", y)
print(f"🎉 Done. features.npy: {X.shape}, labels.npy: {y.shape}")
