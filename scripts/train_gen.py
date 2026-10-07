"""Conditional DDPM on ChestMNIST 64px. Optionally withholds a finding pair
(drops every training image that has BOTH findings). Multi-hot conditioning,
classifier-free guidance with a learned null vector."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from diffusers import UNet2DModel, DDPMScheduler
sys.path.insert(0, str(Path(__file__).parent))
from train_judge import ChestDS

ROOT = Path(__file__).resolve().parent.parent
NAMES = ["atelectasis","cardiomegaly","effusion","infiltration","mass","nodule",
         "pneumonia","pneumothorax","consolidation","edema","emphysema",
         "fibrosis","pleural","hernia"]

class CondUNet(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.unet = UNet2DModel(
            sample_size=64, in_channels=1, out_channels=1, layers_per_block=2,
            block_out_channels=(width, 2 * width, 4 * width, 4 * width),
            down_block_types=("DownBlock2D","DownBlock2D","AttnDownBlock2D","DownBlock2D"),
            up_block_types=("UpBlock2D","AttnUpBlock2D","UpBlock2D","UpBlock2D"),
            class_embed_type="identity")
        d = width * 4
        self.proj = nn.Sequential(nn.Linear(14, d), nn.SiLU(), nn.Linear(d, d))
        # learned null condition; NOT zeros, because all-zeros means "no finding"
        self.null = nn.Parameter(torch.randn(14))

    def forward(self, x, t, c, drop=None):
        if drop is not None:
            c = torch.where(drop[:, None], self.null[None].to(c.dtype), c)
        return self.unet(x, t, class_labels=self.proj(c)).sample

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--withhold", default="none")     # e.g. cardiomegaly+effusion
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--pdrop", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.999)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda")

    ds = ChestDS("train", size=64)
    y = np.asarray(ds.y)
    idx = np.arange(len(y)); info = {"withhold": a.withhold, "n_total": int(len(y))}
    if a.withhold.startswith("random:"):
        n_drop = int(a.withhold.split(":")[1])
        drop = np.random.default_rng(1000 + a.seed).choice(len(y), n_drop, replace=False)
        idx = np.setdiff1d(idx, drop)
        info.update(n_removed=n_drop, n_kept=int(len(idx)))
    elif a.withhold != "none":
        fa, fb = a.withhold.split("+")
        ia, ib = NAMES.index(fa), NAMES.index(fb)
        both = (y[:, ia] == 1) & (y[:, ib] == 1)
        idx = np.where(~both)[0]
        assert ((y[idx, ia] == 1) & (y[idx, ib] == 1)).sum() == 0
        info.update(n_removed=int(both.sum()), n_kept=int(len(idx)))
    print(info, flush=True)

    loader = DataLoader(Subset(ds, idx), batch_size=a.bs, shuffle=True,
                        num_workers=4, drop_last=True, persistent_workers=True)
    def infinite():
        while True:
            for b in loader: yield b
    it = infinite()

    model = CondUNet(a.width).to(dev)
    ema = CondUNet(a.width).to(dev); ema.load_state_dict(model.state_dict()); ema.eval()
    for p in ema.parameters(): p.requires_grad_(False)
    print("params (M):", sum(p.numel() for p in model.parameters()) / 1e6, flush=True)
    sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    out = ROOT / f"checkpoints/gen_{a.tag}_seed{a.seed}.pt"
    t0 = time.time()

    def save(step):
        torch.save({"ema": ema.state_dict(), "step": step, "args": vars(a), "info": info}, out)

    for step in range(1, a.steps + 1):
        x, c = next(it)
        x = x.to(dev) * 2 - 1; c = c.float().to(dev)
        noise = torch.randn_like(x)
        t = torch.randint(0, 1000, (x.shape[0],), device=dev)
        xt = sched.add_noise(x, noise, t)
        drop = torch.rand(x.shape[0], device=dev) < a.pdrop
        for g in opt.param_groups: g["lr"] = a.lr * min(1.0, step / 500)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(xt, t, c, drop)
        loss = F.mse_loss(pred.float(), noise)
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
        if step % 500 == 0 or step == 1:
            print(f"step {step}/{a.steps} loss {loss.item():.4f} "
                  f"{step / (time.time() - t0):.2f} it/s", flush=True)
        if step % 10000 == 0: save(step)
    save(a.steps)
    (ROOT / f"results/gen_{a.tag}_seed{a.seed}_train.json").write_text(json.dumps(info, indent=2))
    print("DONE", out, flush=True)

if __name__ == "__main__":
    main()