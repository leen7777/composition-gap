import argparse
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset, DataLoader
from medmnist import ChestMNIST

ROOT = Path(__file__).resolve().parents[1]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

class ChestDS(Dataset):
    def __init__(self, split, size=64, limit=None):
        ds = ChestMNIST(split=split, download=True, size=size)
        self.x, self.y = ds.imgs, ds.labels.astype("float32")
        if limit:
            self.x, self.y = self.x[:limit], self.y[:limit]
    def __len__(self):
        return len(self.x)
    def __getitem__(self, i):
        return torch.from_numpy(self.x[i]).float().div(255).unsqueeze(0), torch.from_numpy(self.y[i])

def prep(x):
    x = x.repeat(1, 3, 1, 1)
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    return (x - MEAN.to(x)) / STD.to(x)

def build():
    m = torchvision.models.densenet121(weights="IMAGENET1K_V1")
    m.classifier = nn.Linear(1024, 14)
    return m

@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            p = torch.sigmoid(model(prep(x.to(dev))))
        P.append(p.float().cpu().numpy()); Y.append(y.numpy())
    P, Y = np.concatenate(P), np.concatenate(Y)
    aucs = [roc_auc_score(Y[:, c], P[:, c]) if Y[:, c].sum() > 0 else float("nan") for c in range(14)]
    return np.array(aucs), P, Y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--size", type=int, default=64)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"seed={a.seed} device={dev}")

    lim = 500 if a.smoke else None
    ep = 1 if a.smoke else a.epochs
    tr = DataLoader(ChestDS("train", size=a.size, limit=lim), batch_size=a.batch, shuffle=True, num_workers=4, pin_memory=True)
    va = DataLoader(ChestDS("val", size=a.size, limit=lim), batch_size=128, num_workers=4, pin_memory=True)

    model = build().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    crit = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler()
    (ROOT / "checkpoints").mkdir(exist_ok=True); (ROOT / "results").mkdir(exist_ok=True)

    best = -1
    for e in range(ep):
        model.train()
        for i, (x, y) in enumerate(tr):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(prep(x)), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if i % 200 == 0:
                print(f"  epoch {e} step {i}/{len(tr)} loss {loss.item():.4f}", flush=True)
        aucs, _, _ = evaluate(model, va, dev)
        m = np.nanmean(aucs)
        print(f"epoch {e}  mean val AUC {m:.4f}", flush=True)
        if m > best:
            best = m
            torch.save(model.state_dict(), ROOT / f"checkpoints/judge_s{a.size}_seed{a.seed}.pt")
            np.savetxt(ROOT / f"results/judge_s{a.size}_seed{a.seed}.csv", aucs, delimiter=",")
            print(f"  saved (best so far)", flush=True)
    print(f"DONE seed={a.seed} best mean val AUC {best:.4f}")

if __name__ == "__main__":
    main()