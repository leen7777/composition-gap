"""Figure 2: generated samples, control against withheld, both pairs. Same sampling path,
guidance and noise seed as the evaluation runs."""
import argparse, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from diffusers import DDIMScheduler

sys.path.insert(0, str(Path(__file__).parent))
from train_gen import CondUNet, NAMES

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--w", type=float, default=3.0)
ap.add_argument("--steps", type=int, default=100)
a = ap.parse_args()

ROWS = [("cardiomegaly+effusion", "wh_cardiomegaly_effusion"),
        ("effusion+edema", "wh_effusion_edema")]

def load_gen(tag, seed, dev):
    ck = torch.load(ROOT / f"checkpoints/gen_{tag}_seed{seed}.pt", map_location="cpu")
    m = CondUNet(ck["args"]["width"]).to(dev)
    m.load_state_dict(ck["ema"]); m.eval()
    return m

@torch.no_grad()
def sample(model, c, n, dev, g):
    sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2",
                          clip_sample=False)
    sched.set_timesteps(a.steps)
    cc = c[None].repeat(n, 1)
    x = torch.randn(n, 1, 64, 64, device=dev, generator=g)
    null = torch.ones(n, dtype=torch.bool, device=dev)
    for t in sched.timesteps:
        tt = torch.full((n,), int(t), device=dev, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            ec = model(x, tt, cc); eu = model(x, tt, cc, null)
        eps = eu.float() + a.w * (ec.float() - eu.float())
        x = sched.step(eps, t, x).prev_sample
    return (x.clamp(-1, 1) + 1) / 2

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {dev}", flush=True)
    panels = []
    for pair, wh_tag in ROWS:
        fa, fb = pair.split("+")
        c = torch.zeros(14, device=dev)
        c[NAMES.index(fa)] = 1; c[NAMES.index(fb)] = 1
        for label, tag in [("control", "full"), ("withheld", wh_tag)]:
            model = load_gen(tag, a.seed, dev)
            g = torch.Generator(device=dev).manual_seed(1234)
            panels.append((f"{fa[:6]}+{fb[:6]}\n{label}", sample(model, c, a.n, dev, g).cpu()))
            print(f"  sampled {pair} / {label}", flush=True)
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    nrow, ncol = len(panels), a.n
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 0.85, nrow * 0.95))
    for r, (label, imgs) in enumerate(panels):
        for ci in range(ncol):
            ax = axes[r, ci]
            ax.imshow(imgs[ci, 0], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#cccccc"); s.set_linewidth(0.5)
            if ci == 0:
                ax.set_ylabel(label, fontsize=7, rotation=0, ha="right", va="center",
                              labelpad=28, color="#1a1a1a")
    fig.subplots_adjust(wspace=0.05, hspace=0.08, left=0.17, right=0.99, top=0.99, bottom=0.01)
    for ext in ("png", "pdf"):
        out = ROOT / f"results/fig2_samples.{ext}"
        fig.savefig(out, dpi=600, bbox_inches="tight")
        print("wrote", out)

if __name__ == "__main__":
    main()
