"""Per-run label-count table (PREREGISTRATION Section 9).

For every training set actually used (full control, each withheld pair, random
ablation), report how many images of each of the 14 findings that training set
contains and how many it lost relative to the full split.

Reproduces the withholding logic in scripts/train_gen.py exactly:
  pair      : drop every image where y[:, a] == 1 and y[:, b] == 1
  random:N  : rng = np.random.default_rng(1000 + seed); choice(len(y), N, replace=False)

No model is loaded and nothing is trained. Writes results/label_counts.csv.

Run:  python scripts/label_counts.py
"""

import numpy as np
import pandas as pd
from medmnist import ChestMNIST

LABELS = [
    "atelectasis", "cardiomegaly", "effusion", "infiltration", "mass",
    "nodule", "pneumonia", "pneumothorax", "consolidation", "edema",
    "emphysema", "fibrosis", "pleural", "hernia",
]

PAIRS = {
    "cardiomegaly+effusion": (1, 2),
    "effusion+edema": (2, 9),
}

N_RANDOM = 741          # size of the largest withheld pair, per Section 9
SEEDS = [0, 1, 2]


def main():
    ds = ChestMNIST(split="train", size=64, download=False)
    y = np.asarray(ds.labels).astype(np.int64)
    n_total = len(y)
    full_counts = y.sum(0)
    print(f"train split: {n_total} images, 14 findings", flush=True)

    rows = []

    def add(run, seed, idx):
        kept = y[idx]
        counts = kept.sum(0)
        rec = {
            "run": run,
            "seed": seed,
            "n_images": int(len(idx)),
            "n_images_lost": int(n_total - len(idx)),
        }
        for j, name in enumerate(LABELS):
            rec[f"{name}_kept"] = int(counts[j])
            rec[f"{name}_lost"] = int(full_counts[j] - counts[j])
        rows.append(rec)

    all_idx = np.arange(n_total)

    # full-data control: identical for every seed, listed once
    add("full", "all", all_idx)

    # withheld pairs: deterministic, identical for every seed, listed once
    for name, (a, b) in PAIRS.items():
        both = (y[:, a] == 1) & (y[:, b] == 1)
        idx = all_idx[~both]
        assert not ((y[idx][:, a] == 1) & (y[idx][:, b] == 1)).any()
        add(f"withheld:{name}", "all", idx)

    # random ablation: depends on seed
    for s in SEEDS:
        rng = np.random.default_rng(1000 + s)
        drop = rng.choice(n_total, N_RANDOM, replace=False)
        idx = np.setdiff1d(all_idx, drop)
        add(f"random:{N_RANDOM}", s, idx)

    df = pd.DataFrame(rows)
    out = "results/label_counts.csv"
    df.to_csv(out, index=False)

    # compact view for the paper: what each run lost, per finding
    lost = df[["run", "seed", "n_images_lost"] + [f"{n}_lost" for n in LABELS]]
    lost.columns = ["run", "seed", "images"] + LABELS
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    print("\nimages lost per finding relative to the full training split:\n")
    print(lost.to_string(index=False))
    print(f"\nfull table written to {out}")


if __name__ == "__main__":
    main()