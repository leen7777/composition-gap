"""Calibrate and freeze the 3 judge seeds (64px). Validation split only.
Writes results/judge_frozen.json: thresholds (90% specificity), val AUCs,
checkpoint hashes, and real-image reference rates with bootstrap CIs."""
import json, hashlib, sys
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
sys.path.insert(0, str(Path(__file__).parent))
from train_judge import ChestDS, build, evaluate

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["atelectasis","cardiomegaly","effusion","infiltration","mass","nodule",
         "pneumonia","pneumothorax","consolidation","edema","emphysema",
         "fibrosis","pleural","hernia"]
PAIRS = [("cardiomegaly","effusion"), ("effusion","edema")]
SPEC, NBOOT, SEEDS = 0.90, 1000, [0, 1, 2]
rng = np.random.default_rng(0)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

dev = torch.device("cuda")
loader = DataLoader(ChestDS("val", size=64), batch_size=256, num_workers=4)
out = {"size": 64, "specificity_target": SPEC, "split": "val", "seeds": {}}

for s in SEEDS:
    ck = ROOT / f"checkpoints/judge_seed{s}.pt"
    m = build(); m.load_state_dict(torch.load(ck, map_location="cpu")); m.to(dev)
    aucs, P, Y = evaluate(m, loader, dev)
    thr = np.array([np.quantile(P[Y[:, c] == 0, c], SPEC) for c in range(14)])
    B = P > thr                                   # judge-positive matrix
    rec = {"checkpoint": str(ck.name), "sha256": sha(ck),
           "val_auc": dict(zip(NAMES, map(float, aucs))),
           "threshold": dict(zip(NAMES, map(float, thr))),
           "sensitivity": {NAMES[c]: float(B[Y[:, c] == 1, c].mean()) for c in range(14)},
           "judge_pos_rate_val": {NAMES[c]: float(B[:, c].mean()) for c in range(14)},
           "pairs": {}}
    for a, b in PAIRS:
        ia, ib = NAMES.index(a), NAMES.index(b)
        both = B[:, ia] & B[:, ib]
        real = (Y[:, ia] == 1) & (Y[:, ib] == 1)
        n = len(P)
        jr, pa, pb = [], [], []
        for _ in range(NBOOT):
            idx = rng.integers(0, n, n)
            r = real[idx]
            if r.sum() == 0: continue
            jr.append(both[idx][r].mean()); pa.append(B[idx, ia].mean()); pb.append(B[idx, ib].mean())
        rec["pairs"][f"{a}+{b}"] = {
            "n_val_both_labels": int(real.sum()),
            "J_real": float(both[real].mean()), "J_real_ci95": ci(jr),
            "judge_pos_rate_A": float(B[:, ia].mean()), "judge_pos_rate_A_ci95": ci(pa),
            "judge_pos_rate_B": float(B[:, ib].mean()), "judge_pos_rate_B_ci95": ci(pb),
            "independence_baseline_pA_pB": float(B[:, ia].mean() * B[:, ib].mean())}
    out["seeds"][str(s)] = rec
    print(f"seed {s}: mean AUC {np.nanmean(aucs):.4f}", flush=True)

(ROOT / "results/judge_frozen.json").write_text(json.dumps(out, indent=2))
print("wrote results/judge_frozen.json")