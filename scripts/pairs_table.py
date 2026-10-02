from pathlib import Path
import itertools, csv
from medmnist import ChestMNIST

SIZE = 64
ROOT = Path(__file__).resolve().parents[1]
KEEP = ["atelectasis", "cardiomegaly", "effusion", "edema", "emphysema", "consolidation", "infiltration"]

tr = ChestMNIST(split="train", download=True, size=SIZE)
va = ChestMNIST(split="val", download=True, size=SIZE).labels
te = ChestMNIST(split="test", download=True, size=SIZE).labels
y = tr.labels
idx = {v.lower(): int(k) for k, v in tr.info["label"].items()}
N = len(y)

rows = []
for a, b in itertools.combinations(KEEP, 2):
    ia, ib = idx[a], idx[b]
    both = int(((y[:, ia] == 1) & (y[:, ib] == 1)).sum())
    la, lb = int(y[:, ia].sum()), int(y[:, ib].sum())
    vb = int(((va[:, ia] == 1) & (va[:, ib] == 1)).sum())
    tb = int(((te[:, ia] == 1) & (te[:, ib] == 1)).sum())
    rows.append([a, b, both, vb, tb, round(both / (la * lb / N), 2), round(100 * both / la, 1), round(100 * both / lb, 1)])

rows.sort(key=lambda r: -r[2])
print(f"{'pair':36s}{'train':>7}{'val':>6}{'test':>6}{'lift':>7}{'%A':>7}{'%B':>7}")
for r in rows:
    print(f"{r[0] + '+' + r[1]:36s}{r[2]:>7}{r[3]:>6}{r[4]:>6}{r[5]:>7}{r[6]:>7}{r[7]:>7}")

with open(ROOT / "results" / "pairs.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["a", "b", "train", "val", "test", "lift", "pct_a_lost", "pct_b_lost"])
    w.writerows(rows)
print("\nwrote results/pairs.csv")