"""Qualitative sample grids for the paper (put this file in composition-gap/scripts/).

For each pair, generator seed and guidance scale it draws N unselected samples (default 16, a 4x4 grid)
from the CONTROL generator (tag 'full') and the WITHHELD generator (tag 'wh_<A>_<B>'), using the same
DDIM + classifier-free-guidance path and the same initial noise (seed 1234) as sample_eval.py and
make_sample_panel.py. The 3 frozen judges (checkpoints/judge_seed{0,1,2}.pt, thresholds from
results/judge_frozen.json) mark each sample green (majority detects both conditioned findings) or red.

Writes results/sample_grids/*.png and results/sample_grids/manifest.json
(manifest.json is what build_manuscript.py --figures reads).

Example:
    python scripts/make_sample_grids.py --seeds 0 --ws 3.0
    python scripts/make_sample_grids.py --seeds 0 1 2 --ws 1.0 2.0 3.0 --n 16
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from diffusers import DDIMScheduler

sys.path.insert(0, str(Path(__file__).parent))
from train_gen import CondUNet, NAMES
from train_judge import build as build_judge, prep

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0])          # generator seeds to plot
ap.add_argument("--ws", type=float, nargs="+", default=[3.0])         # guidance scales (one 'configuration' each)
ap.add_argument("--pairs", nargs="+", default=["cardiomegaly+effusion", "effusion+edema"])
ap.add_argument("--n", type=int, default=16)                          # 16 -> 4x4 grid
ap.add_argument("--cols", type=int, default=4)
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--noise-seed", type=int, default=1234)
ap.add_argument("--out", default="results/sample_grids")
a = ap.parse_args()
assert a.n % a.cols == 0, "--n must be a multiple of --cols"
rows = a.n // a.cols
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out_dir = ROOT / a.out
out_dir.mkdir(parents=True, exist_ok=True)
GOOD, BAD = "#2e7d32", "#c62828"


def load_gen(tag, seed):
    ck = torch.load(ROOT / f"checkpoints/gen_{tag}_seed{seed}.pt", map_location="cpu")
    m = CondUNet(ck["args"]["width"]).to(dev)
    m.load_state_dict(ck["ema"]); m.eval()
    return m


@torch.no_grad()
def sample(model, c, n, w):
    g = torch.Generator(device=dev).manual_seed(a.noise_seed)        # identical noise for every condition
    sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", clip_sample=False)
    sched.set_timesteps(a.steps)
    cc = c[None].repeat(n, 1)
    x = torch.randn(n, 1, 64, 64, device=dev, generator=g)
    null = torch.ones(n, dtype=torch.bool, device=dev)
    for t in sched.timesteps:
        tt = torch.full((n,), int(t), device=dev, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            ec = model(x, tt, cc); eu = model(x, tt, cc, null)
        eps = eu.float() + w * (ec.float() - eu.float())
        x = sched.step(eps, t, x).prev_sample
    return ((x.clamp(-1, 1) + 1) / 2).cpu()


# frozen judges
frozen = json.load(open(ROOT / "results/judge_frozen.json"))
judges = []
for s in ["0", "1", "2"]:
    jm = build_judge(); jm.load_state_dict(torch.load(ROOT / f"checkpoints/judge_seed{s}.pt", map_location="cpu"))
    jm.to(dev).eval()
    thr = torch.tensor([frozen["seeds"][s]["threshold"][n] for n in NAMES], device=dev)
    judges.append((jm, thr))


@torch.no_grad()
def detect(x):
    """x: [n,1,64,64] in [0,1] -> bool [3 judges, n, 14]"""
    out = []
    for jm, thr in judges:
        with torch.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            p = torch.sigmoid(jm(prep(x.to(dev)))).float()
        out.append((p > thr).cpu().numpy())
    return np.stack(out)


def draw_grid(ax, imgs, ok):
    h = w = 64; pad = 6
    canvas = np.ones((rows * (h + pad) + pad, a.cols * (w + pad) + pad, 3))
    for k, im in enumerate(imgs):
        r, c = divmod(k, a.cols)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        canvas[y:y + h, x:x + w] = np.repeat(im[..., None], 3, axis=2)
    ax.imshow(canvas, interpolation="nearest")
    for k in range(len(imgs)):
        r, c = divmod(k, a.cols)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        ax.add_patch(Rectangle((x - 1.5, y - 1.5), w + 3, h + 3, fill=False, lw=1.6, edgecolor=GOOD if ok[k] else BAD))
    ax.axis("off")


manifest = []
for pair in a.pairs:
    fa, fb = pair.split("+"); ia, ib = NAMES.index(fa), NAMES.index(fb)
    cvec = torch.zeros(14, device=dev); cvec[ia] = 1; cvec[ib] = 1
    for seed in a.seeds:
        models = {"control": load_gen("full", seed), "withheld": load_gen(f"wh_{fa}_{fb}", seed)}
        for w in a.ws:
            cfg_name = f"w={w:g}, {a.steps} DDIM steps"
            entry = {"dataset": "ChestMNIST", "family": "DDPM U-Net", "config": cfg_name, "pair": [fa, fb],
                     "seed": seed, "n": a.n, "guidance": w, "steps": a.steps, "conditions": {}}
            fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.5))
            for ax, cond in zip(axes, ["control", "withheld"]):
                imgs = sample(models[cond], cvec, a.n, w)
                det = detect(imgs)                                   # [3, n, 14]
                vote = det.sum(0) * 2 > det.shape[0]                 # majority of 3 judges
                ok = vote[:, ia] & vote[:, ib]
                draw_grid(ax, imgs[:, 0].numpy(), ok)
                ax.set_title(f"{cond}: {int(ok.sum())}/{a.n} judged to show both", fontsize=9)
                entry["conditions"][cond] = {
                    "joint_rate_majority": float(ok.mean()),
                    "joint_rate_per_judge": [float((d[:, ia] & d[:, ib]).mean()) for d in det],
                    "rate_A_per_judge": [float(d[:, ia].mean()) for d in det],
                    "rate_B_per_judge": [float(d[:, ib].mean()) for d in det]}
            fig.suptitle(f"ChestMNIST | DDPM U-Net ({cfg_name}) | {fa} + {fb} | seed {seed}", fontsize=9.5, y=0.99)
            fig.text(0.5, 0.01, "green frame: majority of judges detect both conditioned findings; red: not. "
                     "Same initial noise in both panels; images not selected.", ha="center", fontsize=7)
            fig.tight_layout(rect=(0, 0.04, 1, 0.95))
            fname = f"ChestMNIST__{fa}-{fb}__seed{seed}__w{w:g}.png"
            fig.savefig(out_dir / fname, dpi=300); plt.close(fig)
            entry["file"] = fname
            manifest.append(entry)
            print("wrote", fname, flush=True)
        del models
        if dev.type == "cuda": torch.cuda.empty_cache()

(out_dir / "manifest.json").write_text(json.dumps({"dry_run": False, "entries": manifest}, indent=2))
print("wrote", out_dir / "manifest.json")