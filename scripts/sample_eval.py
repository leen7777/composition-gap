"""Sample from a trained generator (DDIM + classifier-free guidance) and score
with the 3 frozen judges. Reports J_AB, R = J_AB/J_real, C = J_AB/(pA*pB)."""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
from diffusers import DDIMScheduler
sys.path.insert(0, str(Path(__file__).parent))
from train_gen import CondUNet, NAMES
from train_judge import build as build_judge, prep

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--seed", type=int, default=0)        # generator seed
ap.add_argument("--pair", required=True)              # e.g. cardiomegaly+effusion
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--w", type=float, default=2.0)       # guidance scale
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--bs", type=int, default=500)
a = ap.parse_args()
dev = torch.device("cuda")
frozen = json.load(open(ROOT / "results/judge_frozen.json"))
fa, fb = a.pair.split("+"); ia, ib = NAMES.index(fa), NAMES.index(fb)

ck = torch.load(ROOT / f"checkpoints/gen_{a.tag}_seed{a.seed}.pt", map_location="cpu")
gen_model = CondUNet(ck["args"]["width"]).to(dev)
gen_model.load_state_dict(ck["ema"]); gen_model.eval()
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
            ec = gen_model(x, tt, c); eu = gen_model(x, tt, c, null)
        eps = eu.float() + a.w * (ec.float() - eu.float())
        x = sched.step(eps, t, x).prev_sample
    return (x.clamp(-1, 1) + 1) / 2

def cond(*idx):
    c = torch.zeros(14, device=dev)
    for i in idx: c[i] = 1
    return c

conds = {"AB": cond(ia, ib), "A": cond(ia), "B": cond(ib), "none": cond(), "uncond": gen_model.null.detach()}
imgs = {}
for name, c in conds.items():
    out = []
    for i in range(0, a.n, a.bs):
        out.append(sample(c[None].repeat(min(a.bs, a.n - i), 1)).cpu())
    imgs[name] = torch.cat(out)
    print("sampled", name, tuple(imgs[name].shape), flush=True)

# quick look at the AB samples
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(4, 8, figsize=(12, 6))
for k, axx in enumerate(ax.ravel()):
    axx.imshow(imgs["AB"][k, 0], cmap="gray"); axx.axis("off")
fig.savefig(ROOT / f"results/samples_{a.tag}_s{a.seed}_{a.pair}_w{a.w}.png", dpi=100)

rng = np.random.default_rng(0)
def boot(v):
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

res = {"tag": a.tag, "gen_seed": a.seed, "pair": a.pair, "n": a.n, "w": a.w,
       "ddim_steps": a.steps, "judges": {}}
for s in ["0", "1", "2"]:
    jm = build_judge(); jm.load_state_dict(torch.load(ROOT / f"checkpoints/judge_seed{s}.pt", map_location="cpu"))
    jm.to(dev).eval()
    thr = torch.tensor([frozen["seeds"][s]["threshold"][n] for n in NAMES], device=dev)
    fz = frozen["seeds"][s]["pairs"][a.pair]
    r = {"J_real": fz["J_real"], "baseline_pApB": fz["independence_baseline_pA_pB"]}
    for name, x in imgs.items():
        pos = []
        for i in range(0, len(x), 250):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                p = torch.sigmoid(jm(prep(x[i:i+250].to(dev)))).float()
            pos.append((p > thr).cpu().numpy())
        pos = np.concatenate(pos)
        both = (pos[:, ia] & pos[:, ib]).astype(float)
        r[f"J_{name}"] = float(both.mean()); r[f"J_{name}_ci95"] = boot(both)
        r[f"posA_{name}"] = float(pos[:, ia].mean()); r[f"posB_{name}"] = float(pos[:, ib].mean())
    r["R"] = r["J_AB"] / r["J_real"]
    r["C"] = r["J_AB"] / r["baseline_pApB"]
    r["J_AB_over_J_uncond"] = r["J_AB"] / max(r["J_uncond"], 1e-9)
    r["gate2_pass"] = bool(r["R"] >= 0.5 and r["J_AB"] >= 3 * r["J_uncond"])
    res["judges"][s] = r
    print(f"judge {s}: J_AB {r['J_AB']:.3f}  J_real {r['J_real']:.3f}  R {r['R']:.2f}  C {r['C']:.1f}", flush=True)

out = ROOT / f"results/eval_{a.tag}_s{a.seed}_{a.pair}_w{a.w}.json"
out.write_text(json.dumps(res, indent=2)); print("wrote", out)