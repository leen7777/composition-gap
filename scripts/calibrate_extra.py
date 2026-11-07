"""Recalibrate the three frozen judges at 80% and 95% specificity.

Preregistration Section 6 fixes the primary operating point at 90% specificity and
promises 80% and 95% as a sensitivity check. This script produces the reference
quantities that check needs. It does NOT retrain or modify any judge: it only runs
the frozen checkpoints over the validation split and derives alternative thresholds
from the same probabilities the original calibration used.

Everything that depends on the operating point is recomputed per specificity:

  threshold[class]                per-class, at the target specificity
  pairs[pair]["J_real"]           judge-detected both-rate on real validation
                                  images carrying BOTH labels
  pairs[pair]["independence_baseline_pA_pB"]
                                  product of the judge's detection rates for A and
                                  for B over ALL validation images

That third quantity is the denominator of equation (1). It is threshold-dependent,
so re-thresholding the generated samples without recomputing it would compare a
new numerator against an old denominator.

As a correctness check the script also re-derives the 90% values and compares them
against results/judge_frozen.json. If the 90% block does not reproduce, the rest of
the output should not be trusted -- the comparison is printed, not silently passed.

Writes results/judge_thresholds_extra.json
Run on a GPU node. Three forward passes over 11,219 validation images.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).parent))
from train_gen import NAMES
from train_judge import build as build_judge, prep

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--specs", type=float, nargs="+", default=[0.80, 0.90, 0.95])
ap.add_argument("--pairs", nargs="+",
                default=["cardiomegaly+effusion", "effusion+edema"])
ap.add_argument("--bs", type=int, default=250)
a = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device", dev, flush=True)

# ---------------------------------------------------------------- validation data
from medmnist import ChestMNIST
ds = ChestMNIST(split="val", download=False, size=64)
imgs = np.asarray(ds.imgs)
labels = np.asarray(ds.labels)
assert imgs.shape[1:] == (64, 64), f"expected 64x64 images, got {imgs.shape[1:]}"
assert labels.shape[1] == 14, f"expected 14 labels, got {labels.shape[1]}"
print(f"validation: {len(imgs)} images", flush=True)

x_all = torch.from_numpy(imgs).float().unsqueeze(1) / 255.0   # (N,1,64,64) in [0,1]

# ---------------------------------------------------------------- score each judge
frozen = json.load(open(ROOT / "results/judge_frozen.json"))
out = {"specs": a.specs, "note": "frozen judges, re-thresholded only", "seeds": {}}

for s in ["0", "1", "2"]:
    jm = build_judge()
    jm.load_state_dict(torch.load(ROOT / f"checkpoints/judge_seed{s}.pt",
                                  map_location="cpu"))
    jm.to(dev).eval()

    probs = []
    for i in range(0, len(x_all), a.bs):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                             enabled=(dev.type == "cuda")):
            p = torch.sigmoid(jm(prep(x_all[i:i + a.bs].to(dev)))).float()
        probs.append(p.cpu().numpy())
    probs = np.concatenate(probs)
    print(f"judge {s}: scored {probs.shape}", flush=True)

    block = {}
    for spec in a.specs:
        target_fpr = 1.0 - spec
        thr = {}
        for c, name in enumerate(NAMES):
            fpr, tpr, t = roc_curve(labels[:, c], probs[:, c])
            thr[name] = float(t[np.argmin(np.abs(fpr - target_fpr))])

        thr_vec = np.array([thr[n] for n in NAMES])
        det = probs > thr_vec                      # (N,14) boolean detections

        pairs = {}
        for pair in a.pairs:
            fa, fb = pair.split("+")
            ia, ib = NAMES.index(fa), NAMES.index(fb)
            both_lab = (labels[:, ia] == 1) & (labels[:, ib] == 1)
            pairs[pair] = {
                "J_real": float((det[both_lab, ia] & det[both_lab, ib]).mean()),
                "n_both_label": int(both_lab.sum()),
                "independence_baseline_pA_pB":
                    float(det[:, ia].mean() * det[:, ib].mean()),
                "pA_detect_all": float(det[:, ia].mean()),
                "pB_detect_all": float(det[:, ib].mean()),
            }
        block[f"{spec:.2f}"] = {"threshold": thr, "pairs": pairs}

    out["seeds"][s] = block

    # ------------------------------------------------ reproduce the 90% block
    if "0.90" in block:
        print(f"  judge {s}: 90% reproduction check against judge_frozen.json")
        fz = frozen["seeds"][s]
        for name in NAMES[:4]:
            got, want = block["0.90"]["threshold"][name], fz["threshold"][name]
            print(f"    thr {name:14s} derived {got: .5f}  frozen {want: .5f}"
                  f"  diff {got - want:+.6f}")
        for pair in a.pairs:
            g = block["0.90"]["pairs"][pair]
            w = fz["pairs"][pair]
            print(f"    {pair}: J_real {g['J_real']:.4f} vs {w['J_real']:.4f}"
                  f" | baseline {g['independence_baseline_pA_pB']:.6f}"
                  f" vs {w['independence_baseline_pA_pB']:.6f}")

dest = ROOT / "results/judge_thresholds_extra.json"
json.dump(out, open(dest, "w"), indent=1)
print("\nwrote", dest)
print("Check the 90% reproduction above before using the 80% and 95% blocks.")