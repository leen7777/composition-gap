"""Exploratory: does J_AB = posA_A * posB_B hold across many finding pairs?

Declared exploratory and post hoc (13 Oct 2026), after the confirmatory results were
read. Not a preregistered outcome.

Main results gave C_gen = J_AB / (posA_A * posB_B) close to 1 for the control models on
the two withheld pairs (0.89 and 1.03). This sweep asks whether that is a general
property of the generator or a coincidence of two pairs, by conditioning an already
trained control on every pair of Gate-1-passing findings.

Two questions:
  1. Is C_gen near 1 across all pairs? -> composition is multiplicative in general.
  2. Does C_gen rise with the pair's real-world lift? If not, the model has learned
     each finding's appearance and nothing about their joint structure.

Sampling path is copied from sample_eval.py (same scheduler, guidance form, EMA weights,
noise generator seed) so values are comparable with the confirmatory results.

Costs sampling only; no training. Scores each condition immediately and discards the
images, and appends to its output file after every condition, so a job that hits the
time limit can be resubmitted and will resume where it stopped.

Usage
    python scripts/independence_sweep.py --tag full --seed 0 --w 3.0 --n 1000
    python scripts/independence_sweep.py --tag full --seed 0 --w 3.0 --analyze-only
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler

sys.path.insert(0, str(Path(__file__).parent))
from train_gen import CondUNet, NAMES
from train_judge import build as build_judge, prep

ROOT = Path(__file__).resolve().parent.parent

# Findings that passed Gate 1 at 64px (validation AUC >= 0.82), mean over three judges.
# mass (0.835) passed on AUC but was excluded on resolution grounds; --with-mass adds it.
GATE1 = ["cardiomegaly", "effusion", "edema", "hernia", "pneumothorax", "emphysema"]

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="full")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n", type=int, default=1000)       # exploratory: half the confirmatory n
ap.add_argument("--w", type=float, default=3.0)      # must match the confirmatory setting
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--bs", type=int, default=500)
ap.add_argument("--with-mass", action="store_true")
ap.add_argument("--analyze-only", action="store_true")
a = ap.parse_args()

OUT = ROOT / f"results/independence_{a.tag}_s{a.seed}_w{a.w}.json"
findings = GATE1 + (["mass"] if a.with_mass else [])
pairs = list(itertools.combinations(findings, 2))


# ---------------------------------------------------------------- real-data lift

def real_lift():
    """P(A,B) / (P(A) P(B)) on the training split, plus raw counts."""
    from medmnist import ChestMNIST
    y = np.asarray(ChestMNIST(split="train", size=64, download=False).labels).astype(int)
    n = len(y)
    p = y.mean(0)
    out = {}
    for fa, fb in pairs:
        ia, ib = NAMES.index(fa), NAMES.index(fb)
        both = int(((y[:, ia] == 1) & (y[:, ib] == 1)).sum())
        joint = both / n
        denom = p[ia] * p[ib]
        out[f"{fa}+{fb}"] = dict(n_both=both, p_joint=joint,
                                 p_a=float(p[ia]), p_b=float(p[ib]),
                                 lift=float(joint / denom) if denom > 0 else None)
    return out


# ---------------------------------------------------------------- sampling + scoring

def run_sampling():
    dev = torch.device("cuda")
    frozen = json.load(open(ROOT / "results/judge_frozen.json"))

    ck = torch.load(ROOT / f"checkpoints/gen_{a.tag}_seed{a.seed}.pt", map_location="cpu")
    gen_model = CondUNet(ck["args"]["width"]).to(dev)
    gen_model.load_state_dict(ck["ema"])
    gen_model.eval()
    g = torch.Generator(device=dev).manual_seed(1234)   # same seed as sample_eval.py

    @torch.no_grad()
    def sample(c):
        sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2",
                              clip_sample=False)
        sched.set_timesteps(a.steps)
        B = c.shape[0]
        x = torch.randn(B, 1, 64, 64, device=dev, generator=g)
        null = torch.ones(B, dtype=torch.bool, device=dev)
        for t in sched.timesteps:
            tt = torch.full((B,), int(t), device=dev, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ec = gen_model(x, tt, c)
                eu = gen_model(x, tt, c, null)
            eps = eu.float() + a.w * (ec.float() - eu.float())
            x = sched.step(eps, t, x).prev_sample
        return (x.clamp(-1, 1) + 1) / 2

    def cond(*idx):
        c = torch.zeros(14, device=dev)
        for i in idx:
            c[i] = 1
        return c

    judges, thrs = {}, {}
    for s in ["0", "1", "2"]:
        jm = build_judge()
        jm.load_state_dict(torch.load(ROOT / f"checkpoints/judge_seed{s}.pt", map_location="cpu"))
        judges[s] = jm.to(dev).eval()
        thrs[s] = torch.tensor([frozen["seeds"][s]["threshold"][n] for n in NAMES], device=dev)

    @torch.no_grad()
    def score(c_vec):
        """Sample a.n images at this condition; return per judge the 14 marginal
        detection rates and the full 14x14 joint-detection matrix."""
        acc = {s: {"pos": np.zeros(14), "joint": np.zeros((14, 14)), "n": 0} for s in judges}
        for i in range(0, a.n, a.bs):
            b = min(a.bs, a.n - i)
            x = sample(c_vec[None].repeat(b, 1))
            for s, jm in judges.items():
                outs = []
                for k in range(0, len(x), 250):
                    with torch.autocast("cuda", dtype=torch.float16):
                        p = torch.sigmoid(jm(prep(x[k:k + 250].to(dev)))).float()
                    outs.append((p > thrs[s]).cpu().numpy())
                pos = np.concatenate(outs).astype(np.float64)
                acc[s]["pos"] += pos.sum(0)
                acc[s]["joint"] += pos.T @ pos
                acc[s]["n"] += len(pos)
        return {s: dict(n=v["n"],
                        pos=(v["pos"] / v["n"]).tolist(),
                        joint=(v["joint"] / v["n"]).tolist())
                for s, v in acc.items()}

    # resume: keep whatever is already on disk
    res = json.loads(OUT.read_text()) if OUT.exists() else {
        "tag": a.tag, "gen_seed": a.seed, "n": a.n, "w": a.w, "ddim_steps": a.steps,
        "findings": findings, "exploratory": True, "conditions": {},
    }
    if res.get("n") != a.n or abs(res.get("w", a.w) - a.w) > 1e-9:
        raise SystemExit(f"{OUT} was written with different n/w; move it aside first")

    todo = [("single", f) for f in findings] + [("pair", f"{x}+{y}") for x, y in pairs]
    todo = [(k, name) for k, name in todo if f"{k}:{name}" not in res["conditions"]]
    print(f"{len(res['conditions'])} conditions done, {len(todo)} to go", flush=True)

    for kind, name in todo:
        idx = [NAMES.index(f) for f in name.split("+")]
        res["conditions"][f"{kind}:{name}"] = score(cond(*idx))
        OUT.write_text(json.dumps(res))          # checkpoint after every condition
        print(f"  done {kind}:{name}", flush=True)

    print("wrote", OUT)
    return res


# ---------------------------------------------------------------- analysis

def analyze():
    res = json.loads(OUT.read_text())
    lifts = real_lift()
    rows = []
    for fa, fb in pairs:
        key = f"pair:{fa}+{fb}"
        if key not in res["conditions"]:
            continue
        ia, ib = NAMES.index(fa), NAMES.index(fb)
        for s in ["0", "1", "2"]:
            jab = res["conditions"][key][s]["joint"][ia][ib]
            pa = res["conditions"][f"single:{fa}"][s]["pos"][ia]
            pb = res["conditions"][f"single:{fb}"][s]["pos"][ib]
            rows.append(dict(pair=f"{fa}+{fb}", seed=a.seed, judge=int(s),                             real_lift=lifts[f"{fa}+{fb}"]["lift"],
                             n_both_real=lifts[f"{fa}+{fb}"]["n_both"],
                             J_AB=round(jab, 4), posA_A=round(pa, 4), posB_B=round(pb, 4),
                             C_gen=round(jab / max(pa * pb, 1e-9), 3)))
    import pandas as pd
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no pair conditions finished yet")
    df.to_csv(ROOT / f"results/independence_sweep_s{a.seed}.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n=== per pair, per judge ===")
    print(df.to_string(index=False))

    m = df.groupby("pair").agg(real_lift=("real_lift", "first"),
                               n_both_real=("n_both_real", "first"),
                               C_gen_mean=("C_gen", "mean"),
                               C_gen_min=("C_gen", "min"),
                               C_gen_max=("C_gen", "max"),
                               posA=("posA_A", "mean"),
                               posB=("posB_B", "mean")).sort_values("real_lift")
    print("\n=== per pair, mean over judges (sorted by real lift) ===")
    print(m.round(3).to_string())

    print(f"\nC_gen over all {len(df)} pair-judge rows: "
          f"mean {df.C_gen.mean():.3f}  median {df.C_gen.median():.3f}  "
          f"min {df.C_gen.min():.3f}  max {df.C_gen.max():.3f}")

    # a marginal below ~0.05 makes C_gen numerically unstable; flag rather than drop
    weak = df[(df.posA_A < 0.05) | (df.posB_B < 0.05)]
    if not weak.empty:
        print(f"\n{len(weak)} rows have a marginal below 0.05 (C_gen unstable here): "
              f"{sorted(weak.pair.unique())}")

    ok = df[(df.posA_A >= 0.05) & (df.posB_B >= 0.05)].dropna(subset=["real_lift"])
    if len(ok) > 4:
        r = ok[["real_lift", "C_gen"]].corr(method="spearman").iloc[0, 1]
        print(f"\nSpearman(real lift, C_gen) over {len(ok)} stable rows: {r:.3f}")
        print("Exploratory and post hoc. Pairs share findings, so rows are not "
              "independent; read as a description, not a test.")
    print("\nwrote results/independence_sweep.csv")


if __name__ == "__main__":
    if not a.analyze_only:
        run_sampling()
    analyze()