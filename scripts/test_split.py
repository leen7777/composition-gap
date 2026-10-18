"""The single preregistered test-split pass: per-finding AUC on test beside validation,
and the real-image joint rates and independence baselines for both pairs. Nothing is
re-selected; no gate is applied. Cannot change the primary verdict."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from train_gen import NAMES
from train_judge import build as build_judge, prep

ROOT = Path(__file__).resolve().parent.parent
PAIRS = ["cardiomegaly+effusion", "effusion+edema"]
BS = 250

def load_split(split):
    from medmnist import ChestMNIST
    ds = ChestMNIST(split=split, size=64, download=False)
    y = np.asarray(ds.labels).astype(int)
    x = torch.from_numpy(np.asarray(ds.imgs)).float() / 255.0
    if x.ndim == 3:
        x = x[:, None]
    return x, y

def score(jm, thr, x, dev):
    probs, dets = [], []
    with torch.no_grad():
        for i in range(0, len(x), BS):
            xb = x[i:i + BS].to(dev)
            if dev.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    p = torch.sigmoid(jm(prep(xb))).float()
            else:
                p = torch.sigmoid(jm(prep(xb))).float()
            probs.append(p.cpu().numpy())
            dets.append((p > thr).cpu().numpy())
    return np.concatenate(probs), np.concatenate(dets)

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frozen = json.load(open(ROOT / "results/judge_frozen.json"))
    print(f"device {dev}", flush=True)
    data = {s: load_split(s) for s in ["val", "test"]}
    for s, (x, y) in data.items():
        print(f"{s}: {len(y)} images", flush=True)
    auc_rows, pair_rows = [], []
    for js in ["0", "1", "2"]:
        jm = build_judge()
        jm.load_state_dict(torch.load(ROOT / f"checkpoints/judge_seed{js}.pt", map_location="cpu"))
        jm = jm.to(dev).eval()
        thr = torch.tensor([frozen["seeds"][js]["threshold"][n] for n in NAMES], device=dev)
        out = {}
        for split in ["val", "test"]:
            x, y = data[split]
            out[split] = score(jm, thr, x, dev)
            print(f"  judge {js} scored {split}", flush=True)
        for k, name in enumerate(NAMES):
            row = dict(judge=int(js), finding=name)
            for split in ["val", "test"]:
                _, y = data[split]
                p, _ = out[split]
                row[f"auc_{split}"] = (round(float(roc_auc_score(y[:, k], p[:, k])), 4)
                                       if 0 < y[:, k].sum() < len(y) else None)
                row[f"n_pos_{split}"] = int(y[:, k].sum())
            if row["auc_val"] is not None and row["auc_test"] is not None:
                row["delta"] = round(row["auc_test"] - row["auc_val"], 4)
            auc_rows.append(row)
        for pair in PAIRS:
            fa, fb = pair.split("+")
            ia, ib = NAMES.index(fa), NAMES.index(fb)
            row = dict(judge=int(js), pair=pair)
            for split in ["val", "test"]:
                _, y = data[split]
                _, d = out[split]
                both = (y[:, ia] == 1) & (y[:, ib] == 1)
                n_both = int(both.sum())
                pa, pb = float(y[:, ia].mean()), float(y[:, ib].mean())
                row[f"n_both_{split}"] = n_both
                row[f"p_A_{split}"] = round(pa, 5)
                row[f"p_B_{split}"] = round(pb, 5)
                row[f"baseline_pApB_{split}"] = round(pa * pb, 6)
                row[f"J_real_{split}"] = (round(float((d[both][:, ia] & d[both][:, ib]).mean()), 4)
                                          if n_both else None)
            pair_rows.append(row)
        del jm
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    auc = pd.DataFrame(auc_rows); pr = pd.DataFrame(pair_rows)
    auc.to_csv(ROOT / "results/test_auc.csv", index=False)
    pr.to_csv(ROOT / "results/test_pair_rates.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
    print("\n=== Table S1: per-judge, per-finding AUC, validation vs test ===")
    print(auc.to_string(index=False))
    print("\n=== mean over judges, by finding ===")
    print(auc.groupby("finding")[["auc_val", "auc_test", "delta"]].mean().round(4)
             .sort_values("auc_val", ascending=False).to_string())
    print("\n=== mean AUC across 14 findings, per judge ===")
    print(auc.groupby("judge")[["auc_val", "auc_test"]].mean().round(4).to_string())
    print("\n=== real-image joint rates and baselines, per pair and judge ===")
    print(pr.to_string(index=False))
    print("\nwrote results/test_auc.csv and results/test_pair_rates.csv")

if __name__ == "__main__":
    main()
