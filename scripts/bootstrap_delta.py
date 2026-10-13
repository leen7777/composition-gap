"""Bootstrap Delta, under both composition-index definitions.

Why two indices
---------------
sample_eval.py computes  C = J_AB / baseline_pApB , where baseline_pApB is
independence_baseline_pA_pB from judge_frozen.json: a REAL-image quantity,
constant for a given (judge, pair) and therefore identical for the control,
withheld and random-ablation models. Call this C_real. Delta in C_real is the
difference in J_AB rescaled by a constant.

PREREGISTRATION Section 6 says C "adjusts for the fact that withholding a pair
also removes support for each finding individually". A real-image baseline
cannot do that. The generator-based index does:

    C_gen = J_AB / (posA_A * posB_B)

posA_A is the model's rate of producing A when conditioned on A alone, and
posB_B likewise for B, so each model is scored against its own single-finding
ability. Both indices are computed, bootstrapped and reported.

Bootstrap
---------
No per-image booleans were saved, only rates over n = 2000 independent
Bernoulli detections. Resampling Binomial(n, p_hat)/n is distributionally
identical to resampling the per-image booleans, so this is a nonparametric
bootstrap of the same estimator. J_AB, posA_A and posB_B come from three
different 2000-sample condition sets and are resampled independently; the
control and the withheld/random model are independent runs.

Run:  python scripts/bootstrap_delta.py
Writes results/bootstrap_delta.csv and results/bootstrap_verdict.csv
"""

import glob
import json

import numpy as np
import pandas as pd

W = 3.0           # primary guidance scale, fixed in Amendment 2
B = 20000         # bootstrap replicates
CONTROL = "full"
RANDOM = "rand741"
SEED = 20261013


def load():
    recs = []
    for path in sorted(glob.glob("results/eval_*.json")):
        d = json.load(open(path))
        if abs(float(d["w"]) - W) > 1e-9:
            continue
        for js, r in d["judges"].items():
            recs.append(dict(
                tag=d["tag"], seed=int(d["gen_seed"]), pair=d["pair"], judge=int(js),
                n=int(d["n"]), J_AB=r["J_AB"], base=r["baseline_pApB"],
                posA_A=r["posA_A"], posB_B=r["posB_B"], J_real=r["J_real"],
            ))
    return pd.DataFrame(recs)


def main():
    df = load()
    if df.empty:
        raise SystemExit(f"no eval files at w={W}")

    tags = sorted(df.tag.unique())
    print(f"w={W}: {len(df)} rows, tags {tags}\n")
    if CONTROL not in tags:
        raise SystemExit(f"control tag {CONTROL!r} not found; tags are {tags}")

    rng = np.random.default_rng(SEED)
    rows = []

    for (pair, seed, judge), g in df.groupby(["pair", "seed", "judge"]):
        g = g.set_index("tag")
        if CONTROL not in g.index:
            print(f"skip {pair} seed={seed} judge={judge}: no control")
            continue
        ctl = g.loc[CONTROL]
        # the withheld model is the remaining tag that is neither control nor random
        others = [t for t in g.index if t not in (CONTROL, RANDOM)]

        for label, tag in [("withheld", others[0] if others else None),
                           ("random", RANDOM if RANDOM in g.index else None)]:
            if tag is None:
                continue
            trt = g.loc[tag]
            n = int(ctl.n)

            def draw(p):
                return rng.binomial(n, p, size=B) / n

            # independent resamples: three condition sets per model, two models
            Jc, Ac, Bc = draw(ctl.J_AB), draw(ctl.posA_A), draw(ctl.posB_B)
            Jt, At, Bt = draw(trt.J_AB), draw(trt.posA_A), draw(trt.posB_B)

            base = float(ctl.base)          # constant, identical for both models
            d_real = (Jc - Jt) / base
            eps = 1e-9
            d_gen = Jc / np.maximum(Ac * Bc, eps) - Jt / np.maximum(At * Bt, eps)

            rec = dict(pair=pair, seed=seed, judge=judge, contrast=label, tag=tag,
                       J_AB_control=ctl.J_AB, J_AB_treat=trt.J_AB,
                       posA_control=ctl.posA_A, posA_treat=trt.posA_A,
                       posB_control=ctl.posB_B, posB_treat=trt.posB_B)

            for name, point, boot in [
                ("real", (ctl.J_AB - trt.J_AB) / base, d_real),
                ("gen", ctl.J_AB / max(ctl.posA_A * ctl.posB_B, eps)
                        - trt.J_AB / max(trt.posA_A * trt.posB_B, eps), d_gen),
            ]:
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rec[f"delta_{name}"] = round(float(point), 4)
                rec[f"lo_{name}"] = round(float(lo), 4)
                rec[f"hi_{name}"] = round(float(hi), 4)
                rec[f"sig_pos_{name}"] = bool(point > 0 and lo > 0)
            rows.append(rec)

    out = pd.DataFrame(rows).sort_values(["pair", "contrast", "seed", "judge"])
    out.to_csv("results/bootstrap_delta.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)

    show = ["pair", "seed", "judge", "delta_real", "lo_real", "hi_real", "sig_pos_real",
            "delta_gen", "lo_gen", "hi_gen", "sig_pos_gen"]
    for label in ["withheld", "random"]:
        sub = out[out.contrast == label]
        if sub.empty:
            continue
        print(f"\n===== contrast: control minus {label} (w={W}, {B} bootstrap replicates) =====")
        print(sub[show].to_string(index=False))

    # Amendment 3: per pair, per judge, Delta > 0 in all 3 seeds with per-seed CI excluding 0.
    # RQ1 supported if that holds for at least 2 of the 3 judges.
    print("\n===== Amendment 3 verdict =====")
    vrows = []
    wh = out[out.contrast == "withheld"]
    for idx in ["real", "gen"]:
        for pair, gp in wh.groupby("pair"):
            qual = []
            for judge, gj in gp.groupby("judge"):
                ok = bool(gj[f"sig_pos_{idx}"].all() and len(gj) == 3)
                qual.append(ok)
                vrows.append(dict(index=idx, pair=pair, judge=judge,
                                  seeds=len(gj),
                                  n_delta_positive=int((gj[f"delta_{idx}"] > 0).sum()),
                                  n_ci_excludes_0=int(gj[f"sig_pos_{idx}"].sum()),
                                  judge_qualifies=ok))
            n_ok = sum(qual)
            verdict = "SUPPORTED" if n_ok >= 2 else "NOT SUPPORTED"
            print(f"  C_{idx:4s}  {pair:24s}  judges qualifying: {n_ok}/3  ->  RQ1 {verdict}")

    pd.DataFrame(vrows).to_csv("results/bootstrap_verdict.csv", index=False)
    print("\nwrote results/bootstrap_delta.csv and results/bootstrap_verdict.csv")


if __name__ == "__main__":
    main()