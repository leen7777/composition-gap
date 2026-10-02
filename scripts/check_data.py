from pathlib import Path
import yaml
from medmnist import ChestMNIST

SIZE = 64
root = Path(__file__).resolve().parents[1]
(root / "configs").mkdir(exist_ok=True)

train = ChestMNIST(split="train", download=True, size=SIZE)
for s in ["train", "val", "test"]:
    ds = train if s == "train" else ChestMNIST(split=s, download=True, size=SIZE)
    print(f"{s:5s} images {ds.imgs.shape}  labels {ds.labels.shape}")

labels = {int(k): v for k, v in train.info["label"].items()}
print("\nLabel order:")
for i, n in sorted(labels.items()):
    print(f"  {i:2d}  {n}")

with open(root / "configs" / "labels.yaml", "w") as f:
    yaml.safe_dump({"size": SIZE, "labels": dict(sorted(labels.items()))}, f, sort_keys=False)

idx = {v.lower(): k for k, v in labels.items()}
y = train.labels
print(f"\nTrain set: {len(y)} images\n\nPair co-occurrence:")
for a, b in [("atelectasis", "effusion"), ("cardiomegaly", "effusion"),
             ("atelectasis", "edema"), ("atelectasis", "emphysema")]:
    if a not in idx or b not in idx:
        print(f"  name not found: {a} or {b}. Available: {sorted(idx)}")
        continue
    ia, ib = idx[a], idx[b]
    both = int(((y[:, ia] == 1) & (y[:, ib] == 1)).sum())
    la, lb = int(y[:, ia].sum()), int(y[:, ib].sum())
    print(f"  {a}+{b}: both={both}  {a}={la}  {b}={lb}")
    
pairs = [("atelectasis", "effusion"), ("cardiomegaly", "effusion"), ("atelectasis", "edema")]
val = ChestMNIST(split="val", download=True, size=SIZE).labels
test = ChestMNIST(split="test", download=True, size=SIZE).labels
print("\nval :", [(a + "+" + b, int(((val[:, idx[a]] == 1) & (val[:, idx[b]] == 1)).sum())) for a, b in pairs])
print("test:", [(a + "+" + b, int(((test[:, idx[a]] == 1) & (test[:, idx[b]] == 1)).sum())) for a, b in pairs])  