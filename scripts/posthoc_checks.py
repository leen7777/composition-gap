"""
posthoc_checks.py — post hoc checks for the composition-gap manuscript revision.

Run from the repository root:
    python scripts/posthoc_checks.py
    python scripts/posthoc_checks.py --results results --figdir figures   # explicit paths

Needs: numpy, pandas, scipy, matplotlib. Section 7 (pair counts) also needs `medmnist`;
it is skipped with a message if medmnist is not installed.

Reads only existing frozen result files; it does not train, sample or modify anything.
Everything here is POST HOC and should be reported as such.

Outputs:
    results/posthoc_checks.csv       every computed number, with the value quoted in the paper
    figures/fig2_relabelled.png      Figure 2 with every point numbered and a key
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--figdir", default="figures")
args = ap.parse_args()
R = args.results
rows = []  # (section, item, computed, quoted_in_paper)


def log(section, item, value, quoted=""):
    rows.append((section, item, value, quoted))
    v = f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)
    print(f"  {item:<62} {v:>14}   {('paper: ' + str(quoted)) if quoted != '' else ''}")


def find_csv(required, hint=""):
    """Return the CSV under results/ (recursively) that contains all `required` columns."""
    hits = []
    for f in sorted(glob.glob(os.path.join(R, "**", "*.csv"), recursive=True)):
        try:
            cols = set(pd.read_csv(f, nrows=0).columns)
        except Exception:
            continue
        if set(required) <= cols and hint in os.path.basename(f):
            hits.append(f)
    return hits


def load_one(required, hint="", label=""):
    hits = find_csv(required, hint)
    if not hits:
        sys.exit(f"Could not find a CSV in {R}/ with columns {sorted(required)} (hint '{hint}') for {label}. "
                 f"Pass --results or edit the column names at the top of this section.")
    if len(hits) > 1:
        print(f"  [note] several files match for {label}; using {hits[0]} (others: {hits[1:]})")
    print(f"  [file] {label}: {hits[0]}")
    return pd.read_csv(hits[0])


# ---------------------------------------------------------------- 1. Table 1, neither-label column
print("\n1. TABLE 1 — 'Eq. (4), neither label' column")
need = {"pair", "judge", "C_judge_neither"}
base = {}
for split in ("test", "val"):
    hits = [f for f in find_csv(need) if split in os.path.basename(f)]
    if hits:
        base[split] = pd.read_csv(hits[0]); print(f"  [file] {split}: {hits[0]}")
table1_old = {"cardiomegaly+effusion": 1.5, "effusion+edema": 2.2, "effusion+pneumothorax": 2.0,
              "effusion+emphysema": 0.9, "pneumothorax+emphysema": 4.7}
for split, df in base.items():
    df = df[df["C_judge_neither"].notna()]
    print(f"  -- {split} split: candidate poolings (which one reproduces the old 1.5/2.2/2.0/0.9/4.7?)")
    for pair, old in table1_old.items():
        g = df[df["pair"] == pair]
        if g.empty:
            continue
        mean_idx = g["C_judge_neither"].mean()
        med_idx = g["C_judge_neither"].median()
        pooled = (g["J_both_neither"].mean() / (g["fp_a"].mean() * g["fp_b"].mean())
                  if {"J_both_neither", "fp_a", "fp_b"} <= set(g.columns) else np.nan)
        log("1_table1_neither", f"{split} {pair}: mean of classifiers", mean_idx, old)
        log("1_table1_neither", f"{split} {pair}: median", med_idx)
        log("1_table1_neither", f"{split} {pair}: pooled rates", pooled)
print("  -> If none reproduces the old values, they were not produced from these files; use 'mean of classifiers'"
      " on test (that is how every other Table 1 column is pooled).")

# ---------------------------------------------------------------- load primary deltas (Tables S5/S6)
print("\n   Loading primary contrasts (Tables S5/S6)")
B = load_one({"pair", "seed", "judge", "contrast", "J_AB_control", "posA_control", "posB_control",
              "delta_real", "lo_real", "hi_real", "delta_gen", "lo_gen", "hi_gen"}, hint="bootstrap_delta",
             label="bootstrap deltas")
SP = load_one({"pair", "seed", "judge", "R_control", "C_control"}, hint="summary_per_seed", label="per-seed summary")
B["C_gen_control"] = B["J_AB_control"] / (B["posA_control"] * B["posB_control"])
B["C_gen_other"] = B["J_AB_treat"] / (B["posA_treat"] * B["posB_treat"])
D = B.merge(SP[["pair", "seed", "judge", "R_control", "C_control"]].rename(columns={"C_control": "C_real_control"}),
            on=["pair", "seed", "judge"], how="left")
D["model"] = np.where(D["contrast"].astype(str).str.contains("rand"), "rand", "wh")
print("  contrast values found:", sorted(D["contrast"].astype(str).unique()))
wh = D[D["model"] == "wh"]
rd = D[D["model"] == "rand"]
PAIRS = sorted(wh["pair"].unique())
log("0_check", "rows: withheld / random", f"{len(wh)}/{len(rd)}", "18/18")
log("0_check", "effusion+edema eq2 control mean (recomputed)", wh[wh.pair == "effusion+edema"]["C_gen_control"].mean(), "1.030")

# ---------------------------------------------------------------- 1b. what denominator does equation (1) use?
print("\n1b. EQUATION (1) DENOMINATOR: label prevalences or detected rates?")
g = D[(D["pair"] == "cardiomegaly+effusion") & (D["model"] == "wh")]
implied = (g["J_AB_control"] / g["C_real_control"]).groupby(g["judge"]).mean()
for j, v in implied.items():
    log("1b_eq1_denominator", f"implied p_A*p_B, classifier {j}", v)
tp = find_csv({"judge", "pair", "baseline_pApB_val"})
if tp:
    T = pd.read_csv(tp[0]); t = T[T["pair"] == "cardiomegaly+effusion"]
    for _, r in t.iterrows():
        log("1b_eq1_denominator", f"baseline_pApB_val in {os.path.basename(tp[0])}, classifier {r['judge']}",
            r["baseline_pApB_val"])
print("  -> If the implied value (~0.018) differs from baseline_pApB_val (~0.0025, the label-prevalence product),"
      " equation (1) used classifier-detected rates. Then check calibrate_judge.py and fix the paper's wording.")

# ---------------------------------------------------------------- 2. sensitivity
print("\n2. SENSITIVITY of the preregistered criterion (normal approximation, post hoc)")
for pair in PAIRS:
    for idx in ("gen", "real"):
        g = wh[wh["pair"] == pair]
        hw = ((g[f"hi_{idx}"] - g[f"lo_{idx}"]) / 2).mean()
        ctrl = g[f"C_{idx}_control"].mean()
        se = hw / 1.96
        log("2_sensitivity", f"{pair} eq{'2' if idx=='gen' else '1'}: mean half-width", hw,
            "0.053" if (idx == "gen" and pair == "effusion+edema") else "")
        log("2_sensitivity", f"{pair} eq{'2' if idx=='gen' else '1'}: half-width / control", hw / ctrl,
            "about 5.1%" if (idx == "gen" and pair == "effusion+edema") else "")
        for rel in (0.05, 0.10):
            p_row = stats.norm.cdf(rel * ctrl / se - 1.96)
            p_clf = p_row ** 3
            p_ind = 3 * p_clf ** 2 * (1 - p_clf) + p_clf ** 3
            tag = f"{pair} eq{'2' if idx=='gen' else '1'} {int(rel*100)}% deficit"
            q = {0.05: "3–14%", 0.10: ">90%"}[rel] if (idx == "gen" and pair == "effusion+edema") else ""
            log("2_sensitivity", tag + ": per row", p_row)
            log("2_sensitivity", tag + ": criterion, classifiers correlated", p_clf, q)
            log("2_sensitivity", tag + ": criterion, classifiers independent", p_ind, q)
    g = wh[wh["pair"] == pair]
    eff = g["delta_gen"].mean() / g["C_gen_control"].mean()
    log("2_sensitivity", f"{pair} eq2: observed relative difference", eff,
        "about 5.3%" if pair == "effusion+edema" else "about -10%")

# ---------------------------------------------------------------- 3. seed as unit of replication
print("\n3. SEED-LEVEL analysis (classifier-averaged difference per seed; t-interval, df = 2)")
for name, df in (("control-withheld", wh), ("control-random", rd)):
    for pair in PAIRS:
        for idx in ("gen", "real"):
            s = df[df["pair"] == pair].groupby("seed")[f"delta_{idx}"].mean().sort_index()
            if len(s) < 2:
                continue
            m, sd, n = s.mean(), s.std(ddof=1), len(s)
            half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
            tag = f"{name} {pair} eq{'2' if idx=='gen' else '1'}"
            q = name == "control-withheld" and pair == "effusion+edema" and idx == "gen"
            log("3_seed_level", tag + ": seed means", ", ".join(f"{v:.3f}" for v in s),
                "0.080, 0.028, 0.055" if q else "")
            log("3_seed_level", tag + ": mean", m, "0.054" if q else "")
            log("3_seed_level", tag + ": 95% CI low", m - half, "-0.010" if q else "")
            log("3_seed_level", tag + ": 95% CI high", m + half, "0.118" if q else "")

# ---------------------------------------------------------------- 4. random ablation under eq 2
print("\n4. RANDOM ABLATION vs WITHHELD (eq. 2)")
for pair in PAIRS:
    r = rd[rd["pair"] == pair]["delta_gen"]; w = wh[wh["pair"] == pair]["delta_gen"]
    q = pair == "effusion+edema"
    log("4_random", f"{pair}: control-random, rows negative", f"{(r < 0).sum()}/{len(r)}", "8/9" if q else "")
    log("4_random", f"{pair}: control-random, mean", r.mean(), "-0.045" if q else "")
    log("4_random", f"{pair}: control-withheld, rows positive", f"{(w > 0).sum()}/{len(w)}", "8/9" if q else "")
    log("4_random", f"{pair}: control-withheld, mean", w.mean(), "0.054" if q else "")
    # random minus withheld, point estimate per row (same seed, same classifier)
    mm = r.reset_index(drop=True) - w.reset_index(drop=True) if len(r) == len(w) else pd.Series(dtype=float)
    key = ["seed", "judge"]
    j = (rd[rd["pair"] == pair][key + ["C_gen_other"]].merge(
        wh[wh["pair"] == pair][key + ["C_gen_other"]], on=key, suffixes=("_rand", "_wh")))
    if "C_gen_other" in D.columns and not j.empty:
        diff = j["C_gen_other_rand"] - j["C_gen_other_wh"]
        log("4_random", f"{pair}: random minus withheld (C_gen), mean", diff.mean())

# ---------------------------------------------------------------- 5. exploratory sweep: seed consistency
print("\n5. EXPLORATORY 15-pair sweep: rank consistency across seeds")
import re as _re
sweep_files = [f for f in find_csv({"pair", "seed", "judge", "C_gen", "J_AB"}) if _re.search(r"_s\d\.csv$", f)]
S = pd.concat([pd.read_csv(f).assign(_src=f) for f in sweep_files], ignore_index=True)
if "seed" not in S.columns:
    S["seed"] = S["_src"].str.extract(r"s(\d)\.csv")[0].astype(int)
print(f"  [file] sweep: {sweep_files}")
M = S.groupby(["pair", "seed"])["C_gen"].mean().unstack()
seeds = list(M.columns)
for a in range(len(seeds)):
    for b in range(a + 1, len(seeds)):
        log("5_sweep", f"Spearman seeds {seeds[a]} vs {seeds[b]}",
            stats.spearmanr(M[seeds[a]], M[seeds[b]])[0], "0.96–0.97")
ratio = (M.max(axis=1) / M.min(axis=1).clip(lower=1e-9)).sort_values(ascending=False)
for p, v in ratio.head(4).items():
    log("5_sweep", f"max/min seed-mean ratio: {p}", v,
        "3.6" if p == "edema+emphysema" else ("3.8" if p == "edema+hernia" else ""))
pm = S.groupby("pair")["C_gen"].mean()
log("5_sweep", "pair-mean C_gen, min", pm.min(), "0.003 (edema+hernia)")
log("5_sweep", "pair-mean C_gen, max", pm.max(), "2.58 (pneumothorax+emphysema)")
if "posA_A" in S.columns:
    log("5_sweep", "smallest single-finding marginal", min(S["posA_A"].min(), S["posB_B"].min()), "0.20 (hernia)")

# ---------------------------------------------------------------- 6. equation (3) against test J_real
print("\n6. EQUATION (3) re-referenced to the test split (S11)")
if "test" in base and "val" in base and "J_AB_real" in base["test"].columns:
    for pair in PAIRS:
        jv = base["val"][base["val"]["pair"] == pair].set_index("judge")["J_AB_real"]
        jt = base["test"][base["test"]["pair"] == pair].set_index("judge")["J_AB_real"]
        g = wh[wh["pair"] == pair]
        r_test = g.apply(lambda x: x["R_control"] * jv[x["judge"]] / jt[x["judge"]], axis=1)
        q = pair == "cardiomegaly+effusion"
        log("6_eq3", f"{pair}: R on test, min", r_test.min(), "2.2" if q else "")
        log("6_eq3", f"{pair}: R on test, max", r_test.max(), "2.7" if q else "")
else:
    print("  skipped: needs judge_baseline_val/test CSVs with J_AB_real")

# ---------------------------------------------------------------- 7. pair-selection counts
print("\n7. VALIDATION CO-OCCURRENCE COUNTS for pair selection (needs medmnist)")
try:
    from medmnist import ChestMNIST
    names = ["atelectasis", "cardiomegaly", "effusion", "infiltration", "mass", "nodule", "pneumonia",
             "pneumothorax", "consolidation", "edema", "emphysema", "fibrosis", "pleural", "hernia"]
    for split in ("train", "val"):
        L = ChestMNIST(split=split, download=True).labels  # labels are identical at every image size
        log("7_counts", f"{split}: n images", len(L), "78,468" if split == "train" else "11,219")
        for a, b in [("cardiomegaly", "effusion"), ("cardiomegaly", "edema"), ("cardiomegaly", "emphysema"),
                     ("effusion", "edema"), ("effusion", "emphysema"), ("edema", "emphysema")]:
            n = int(((L[:, names.index(a)] == 1) & (L[:, names.index(b)] == 1)).sum())
            q = {("train", "cardiomegaly", "effusion"): "741", ("train", "effusion", "edema"): "437",
                 ("val", "cardiomegaly", "effusion"): "90", ("val", "effusion", "edema"): "53",
                 ("val", "effusion", "emphysema"): "28"}.get((split, a, b), "<30 expected" if split == "val" else "")
            log("7_counts", f"{split}: {a}+{b}", n, q)
except ImportError:
    print("  skipped: pip install medmnist")

# ---------------------------------------------------------------- 8. Figure 2, relabelled
print("\n8. FIGURE 2 relabelled")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    lift_col = "real_lift" if "real_lift" in S.columns else ("lift" if "lift" in S.columns else None)
    if lift_col is None:
        raise KeyError("no lift column in sweep files")
    P = S.groupby("pair").agg(lift=(lift_col, "first"), mean=("C_gen", "mean"),
                              lo=("C_gen", "min"), hi=("C_gen", "max")).sort_values("lift").reset_index()
    prereg = {"cardiomegaly+effusion", "effusion+edema"}
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.axhline(1, ls="--", c="0.5", lw=1)
    ax.text(ax.get_xlim()[1] if False else P["lift"].max(), 1.03, "independence", ha="right", va="bottom",
            color="0.4", fontsize=9)
    for i, r in P.iterrows():
        ax.plot([r["lift"]] * 2, [r["lo"], r["hi"]], c="0.6", lw=1.2, zorder=1)
        pre = r["pair"] in prereg
        ax.scatter(r["lift"], r["mean"], s=70 if pre else 40, marker="D" if pre else "o",
                   facecolor="white" if pre else "#2f5d8a", edgecolor="#2f5d8a", lw=1.5, zorder=2)
        ax.annotate(str(i + 1), (r["lift"], r["mean"]), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Training-split lift, P(A,B) / [P(A)P(B)]")
    ax.set_ylabel("Composition index, equation (2)")
    key = "\n".join(f"{i+1}. {p.replace('+', ' + ')}{' *' if p in prereg else ''}" for i, p in enumerate(P["pair"]))
    ax.text(1.02, 1.0, key + "\n\n* preregistered pair", transform=ax.transAxes, va="top", fontsize=7.5)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    os.makedirs(args.figdir, exist_ok=True)
    out = os.path.join(args.figdir, "fig2_relabelled.png")
    fig.savefig(out, dpi=300, bbox_inches="tight"); print(f"  saved {out}")
except Exception as e:
    print(f"  skipped: {e}")

# ---------------------------------------------------------------- save
out = os.path.join(R, "posthoc_checks.csv")
pd.DataFrame(rows, columns=["section", "item", "computed", "quoted_in_paper"]).to_csv(out, index=False)
print(f"\nSaved {out}. Compare 'computed' with 'quoted_in_paper'; any mismatch means the paper text should change.")