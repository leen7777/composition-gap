import json, math
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PAIRS = {"cardiomegaly+effusion": "wh_cardiomegaly_effusion",
         "effusion+edema": "wh_effusion_edema"}

def load(tag, s, pair):
    f = ROOT / f"results/eval_{tag}_s{s}_{pair}_w3.0.json"
    return json.load(open(f)) if f.exists() else None

rows = []
for pair, wh in PAIRS.items():
    for s in range(3):
        ctl, trt, rnd = load("full", s, pair), load(wh, s, pair), load("rand741", s, pair)
        if ctl is None or trt is None:
            continue
        n = ctl["n"]
        for j in "012":
            c, t = ctl["judges"][j], trt["judges"][j]
            base = c["baseline_pApB"]
            se = lambda p: math.sqrt(p * (1 - p) / n)
            d = (c["J_AB"] - t["J_AB"]) / base
            sed = math.sqrt(se(c["J_AB"]) ** 2 + se(t["J_AB"]) ** 2) / base
            row = dict(pair=pair, seed=s, judge=j,
                       R_control=c["R"], R_withheld=t["R"],
                       C_control=c["J_AB"] / base, C_withheld=t["J_AB"] / base,
                       delta=d, lo=d - 1.96 * sed, hi=d + 1.96 * sed,
                       sig_pos=(d - 1.96 * sed) > 0)
            if rnd is not None:
                r = rnd["judges"][j]
                row["C_random"] = r["J_AB"] / base
                row["delta_random"] = (c["J_AB"] - r["J_AB"]) / base
            rows.append(row)

df = pd.DataFrame(rows)
if df.empty:
    print("No complete (control, withheld) pairs evaluated yet."); raise SystemExit
df.to_csv(ROOT / "results/summary_per_seed.csv", index=False)
print(df.round(2).to_string(index=False))
print()
g = df.groupby(["pair", "judge"]).agg(seeds=("seed", "count"),
                                      delta_positive=("delta", lambda x: int((x > 0).sum())),
                                      ci_excludes_0=("sig_pos", "sum"))
print(g.to_string())