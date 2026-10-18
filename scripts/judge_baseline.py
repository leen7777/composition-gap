"""Judge-baseline control for the independence sweep.

The sweep found C_gen = J_AB / (posA_A * posB_B) spanning 0.001 to 3.03 across 15 pairs,
with pairs mixing a lucent finding (pneumothorax, emphysema) and an opacifying one
(edema, effusion, cardiomegaly) strongly suppressed. That pattern is only a property of
the GENERATOR if the judges can co-detect those findings on REAL radiographs. If the
frozen classifiers rarely flag pneumothorax and edema together even on real images that
carry both labels, a low C_gen says nothing about the generator.

This computes the exact real-image analogue of C_gen, substituting ground-truth label
subsets for the generator's conditioning:

    C_judge = P(detect A and B | images labelled A and B)
              / ( P(detect A | labelled A, not B) * P(detect B | labelled B, not A) )

Same three frozen judges, same thresholds. One scoring pass over the split; no sampling.

Reading the result, per pair:
  C_judge also low  -> the suppression is in the measuring instrument. Section 9 of the
                       record becomes a limitation, not a finding.
  C_judge near 1    -> the judges co-detect fine on real images, so the suppression is the
                       generator's. Section 9 stands.

Caveat built into the design: a pair needs enough real images carrying both labels for
P(detect A and B | both) to mean anything. Pairs with almost no real co-occurrence
(hernia+emphysema has none at all) cannot be checked this way, and the script says so
rather than printing a number. That is itself worth reporting: the pairs that most need
the control are the ones it cannot reach.

Default split is validation, matching the baselines already in judge_frozen.json. Pass
--split test only as part of the single preregistered test-split pass.

Run:  python scripts/judge_baseline.py
      python scripts/judge_baseline.py --split test     # once, at the end
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train_gen import NAMES
from train_judge import build as build_judge, prep

ROOT = Path(__file__).resolve().parent.parent

GATE1 = ["cardiomegaly", "effusion", "edema", "hernia", "pneumothorax", "emphysema"]
MIN_BOTH = 25          # below this, report n and refuse to compute the index
B_BOOT = 20000

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="val", choices=["val", "test"])
ap.add_argument("--bs", type=int, default=250)
ap.add_argument("--min-both", type=int, default=MIN_BOTH)
a = ap.parse_args()

pairs = list(itertools.combinations(GATE1, 2))


def main():
    from medmnist import ChestMNIST
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frozen = json.load(open(ROOT / "results/judge_frozen.json"))

    ds = ChestMNIST(split=a.split, size=64, download=False)
    y = np.asarray(ds.labels).astype(int)
    x = torch.from_numpy(np.asarray(ds.imgs)).float() / 255.0
    if x.ndim == 3:
        x = x[:, None]                     # N,1,64,64
    print(f"{a.split}: {len(y)} images on {dev}", flush=True)

    # one scoring pass per judge over the whole split
    detect = {}
    for s in ["0", "1", "2"]:
        jm = build_judge()
        jm.load_state_dict(torch.load(ROOT / f"checkpoints/judge_seed{s}.pt", map_location="cpu"))
        jm = jm.to(dev).eval()
        thr = torch.tensor([frozen["seeds"][s]["threshold"][n] for n in NAMES], device=dev)
        outs = []
        with torch.no_grad():
            for i in range(0, len(x), a.bs):
                xb = x[i:i + a.bs].to(dev)
                if dev.type == "cuda":
                    with torch.autocast("cuda", dtype=torch.float16):
                        p = torch.sigmoid(jm(prep(xb))).float()
                else:
                    p = torch.sigmoid(jm(prep(xb))).float()
                outs.append((p > thr).cpu().numpy())
        detect[s] = np.concatenate(outs).astype(bool)
        print(f"  judge {s} scored", flush=True)
        del jm
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    rng = np.random.default_rng(7)

    def boot_ratio(k_ab, n_ab, k_a, n_a, k_b, n_b):
        """Percentile CI for (k_ab/n_ab) / ((k_a/n_a)(k_b/n_b)) by independent resampling."""
        pab = rng.binomial(n_ab, k_ab / n_ab, B_BOOT) / n_ab
        pa = rng.binomial(n_a, k_a / n_a, B_BOOT) / n_a
        pb = rng.binomial(n_b, k_b / n_b, B_BOOT) / n_b
        r = pab / np.maximum(pa * pb, 1e-9)
        return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]

    rows = []
    for fa, fb in pairs:
        ia, ib = NAMES.index(fa), NAMES.index(fb)
        m_both = (y[:, ia] == 1) & (y[:, ib] == 1)
        m_a = (y[:, ia] == 1) & (y[:, ib] == 0)
        m_b = (y[:, ib] == 1) & (y[:, ia] == 0)
        n_ab, n_a, n_b = int(m_both.sum()), int(m_a.sum()), int(m_b.sum())

        for s in ["0", "1", "2"]:
            d = detect[s]
            rec = dict(pair=f"{fa}+{fb}", judge=int(s),
                       n_both=n_ab, n_a_only=n_a, n_b_only=n_b)
            if n_ab < a.min_both or n_a == 0 or n_b == 0:
                rec.update(computable=False, J_AB_real=None, posA_real=None,
                           posB_real=None, C_judge=None, lo=None, hi=None)
                rows.append(rec)
                continue
            k_ab = int((d[m_both][:, ia] & d[m_both][:, ib]).sum())
            k_a = int(d[m_a][:, ia].sum())
            k_b = int(d[m_b][:, ib].sum())
            jab, pa, pb = k_ab / n_ab, k_a / n_a, k_b / n_b
            lo, hi = boot_ratio(k_ab, n_ab, k_a, n_a, k_b, n_b)

            # False-positive behaviour. Generated images are scored by thresholded
            # detection, so a judge that fires readily on label-negative images inflates
            # J_AB on generated samples; one that never co-fires deflates it. Both are
            # needed to read C_gen. m_neither is the honest reference class: real images
            # carrying neither label, where any co-detection is a false pair.
            m_neither = (y[:, ia] == 0) & (y[:, ib] == 0)
            n_nei = int(m_neither.sum())
            fp_a = float(d[y[:, ia] == 0][:, ia].mean())
            fp_b = float(d[y[:, ib] == 0][:, ib].mean())
            j_nei = float((d[m_neither][:, ia] & d[m_neither][:, ib]).mean()) if n_nei else None

            rec.update(computable=True,
                       J_AB_real=round(jab, 4), posA_real=round(pa, 4),
                       posB_real=round(pb, 4),
                       C_judge=round(jab / max(pa * pb, 1e-9), 3),
                       lo=round(lo, 3), hi=round(hi, 3),
                       fp_a=round(fp_a, 4), fp_b=round(fp_b, 4),
                       n_neither=n_nei,
                       J_both_neither=None if j_nei is None else round(j_nei, 4),
                       C_judge_neither=None if not j_nei else
                       round(j_nei / max(fp_a * fp_b, 1e-9), 3))
            rows.append(rec)

    import pandas as pd
    df = pd.DataFrame(rows)
    out = ROOT / f"results/judge_baseline_{a.split}.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)

    print(f"\n=== real-image composition index, {a.split} split, per judge ===")
    print(df.to_string(index=False))

    ok = df[df.computable]
    if not ok.empty:
        g = ok.groupby("pair").agg(n_both=("n_both", "first"),
                                   C_judge_mean=("C_judge", "mean"),
                                   C_judge_min=("C_judge", "min"),
                                   C_judge_max=("C_judge", "max"))
        # bring in the generated-side numbers if the sweep has been analysed
        sweep = ROOT / "results/independence_sweep.csv"
        if sweep.exists():
            sw = pd.read_csv(sweep).groupby("pair").agg(
                C_gen_mean=("C_gen", "mean"), real_lift=("real_lift", "first"))
            g = g.join(sw, how="left")
            g["gen_over_judge"] = (g.C_gen_mean / g.C_judge_mean).round(3)
        print(f"\n=== mean over judges, pairs with at least {a.min_both} real both-label images ===")
        print(g.round(3).to_string())
        print("\nC_judge near 1 means the judges co-detect that pair on real images, so a low")
        print("C_gen for it is the generator's doing. C_judge also low means the suppression is")
        print("in the instrument, and the sweep's reading of that pair does not hold.")

        fp = ok.groupby("pair").agg(fp_a=("fp_a", "mean"), fp_b=("fp_b", "mean"),
                                    J_both_neither=("J_both_neither", "mean"),
                                    C_judge_neither=("C_judge_neither", "mean"))
        print("\n=== false-positive behaviour (thresholds are set at 90% specificity) ===")
        print(fp.round(4).to_string())
        print("\nfp_a, fp_b: detection rate on real images WITHOUT that label. J_both_neither:")
        print("co-detection on real images with neither label. C_judge_neither: the same index")
        print("computed in that reference class, where any co-detection is spurious. A pair whose")
        print("C_judge_neither is well above 1 means the judge's errors are correlated, which")
        print("inflates C_gen on generated images independently of what the generator drew.")

    skipped = df[~df.computable].pair.unique()
    if len(skipped):
        print(f"\nnot computable (fewer than {a.min_both} real images carrying both labels): "
              f"{sorted(skipped)}")
        print("Report these as unverifiable rather than confirmed either way.")

    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()