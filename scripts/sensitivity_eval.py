"""Operating-point sensitivity check: sample once, score at 80%, 90% and 95%.

Preregistration Section 6 promises the main table re-thresholded at 80% and 95%
specificity alongside the primary 90%. That was planned as a re-analysis of stored
sigmoid outputs, but only per-condition rates were retained, so the samples have to
be regenerated. Regeneration is the expensive part; scoring is not, so this script
samples once and thresholds the same probabilities three times.

Sampling follows scripts/sample_eval.py exactly -- same scheduler, same guidance
formula, same noise seed, same condition set -- so that at --n 2000 --bs 500 the
images are bit-identical to the original run and the 90% block reproduces the
published numbers exactly. At a smaller --n the draws differ, so the 90% block
should agree with the published table within sampling error rather than exactly;
that agreement is the check that the reduced run is sound.

Both composition indices are reported at every operating point:

  C_real = J_AB / (pA pB)       denominator recalibrated per specificity
  C_gen  = J_AB / (posA_A posB_B)

Needs results/judge_thresholds_extra.json from scripts/calibrate_extra.py.
Writes results/sens_{tag}_s{seed}_{pair}_n{n}_w{w}.json
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler

sys.path.insert(0, str(Path(__file__).parent))
from train_gen import CondUNet, NAMES
from train_judge import build as build_judge, prep

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--pair", required=True)
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--w", type=float, default=3.0)
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--bs", type=int, default=500)
a = ap.parse_args()

dev = torch.device("cuda")
extra = json.load(open(ROOT / "results/judge_thresholds_extra.json"))
SPECS = extra["specs"]
fa, fb = a.pair.split("+")
ia, ib = NAMES.index(fa), NAMES.index(fb)

ck = torch.load(ROOT / f"checkpoints/gen_{a.tag}_seed{a.seed}.pt", map_location="cpu")
gen_model = CondUNet(ck["args"]["width"]).to(dev)
gen_model.load_state_dict(ck["ema"])
gen_model.eval()
g = torch.Generator(device=dev).manual_seed(1234)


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


conds = {"AB": cond(ia, ib), "A": cond(ia), "B": cond(ib),
         "none": cond(), "uncond": gen_model.null.detach()}
imgs = {}
for name, c in conds.items():
    out = []
    for i in range(0, a.n, a.bs):
        out.append(sample(c[None].repeat(min(a.bs, a.n - i), 1)).cpu())
    imgs[name] = torch.cat(out)
    print("sampled", name, tuple(imgs[name].shape), flush=True)

rng = np.random.default_rng(0)


def boot(v):
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


res = {"tag": a.tag, "gen_seed": a.seed, "pair": a.pair, "n": a.n, "w": a.w,
       "ddim_steps": a.steps, "specs": SPECS, "judges": {}}

for s in ["0", "1", "2"]:
    jm = build_judge()
    jm.load_state_dict(torch.load(ROOT / f"checkpoints/judge_seed{s}.pt",
                                  map_location="cpu"))
    jm.to(dev).eval()

    # one forward pass per condition; thresholds applied afterwards
    probs = {}
    for name, x in imgs.items():
        acc = []
        for i in range(0, len(x), 250):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                p = torch.sigmoid(jm(prep(x[i:i + 250].to(dev)))).float()
            acc.append(p.cpu().numpy())
        probs[name] = np.concatenate(acc)

    per_spec = {}
    for spec in SPECS:
        key = f"{spec:.2f}"
        blk = extra["seeds"][s][key]
        thr = np.array([blk["threshold"][n] for n in NAMES])
        fz = blk["pairs"][a.pair]

        r = {"J_real": fz["J_real"],
             "baseline_pApB": fz["independence_baseline_pA_pB"]}
        for name, p in probs.items():
            pos = p > thr
            both = (pos[:, ia] & pos[:, ib]).astype(float)
            r[f"J_{name}"] = float(both.mean())
            r[f"J_{name}_ci95"] = boot(both)
            r[f"posA_{name}"] = float(pos[:, ia].mean())
            r[f"posB_{name}"] = float(pos[:, ib].mean())

        r["R"] = r["J_AB"] / max(r["J_real"], 1e-9)
        r["C_real"] = r["J_AB"] / max(r["baseline_pApB"], 1e-9)
        denom_gen = r["posA_A"] * r["posB_B"]
        r["C_gen"] = r["J_AB"] / max(denom_gen, 1e-9)
        r["C_gen_denominator"] = denom_gen
        per_spec[key] = r
        print(f"judge {s} @ {spec:.0%} spec: J_AB {r['J_AB']:.3f}"
              f"  C_real {r['C_real']:.2f}  C_gen {r['C_gen']:.3f}", flush=True)

    res["judges"][s] = per_spec

out = ROOT / f"results/sens_{a.tag}_s{a.seed}_{a.pair}_n{a.n}_w{a.w}.json"
json.dump(res, open(out, "w"), indent=1)
print("\nwrote", out)