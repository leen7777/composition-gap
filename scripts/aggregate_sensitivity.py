"""Build the operating-point sensitivity table from the sens_*.json files.

Reports, for every specificity, the same control-minus-withheld difference the
primary analysis reports, and states whether the preregistered criterion fires.
The criterion (Amendment 3): for a pair, RQ1 is supported if for at least 2 of the
3 classifiers the difference is positive in all 3 seeds with the per-seed interval
excluding zero.

The question this answers is not what the index equals at 80% or 95%, but whether
the verdict is the same at all three operating points. Writes markdown to stdout;
redirect it into results/sensitivity_table.md.
"""
import glob, json, re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WITHHELD = {"cardiomegaly+effusion": "wh_cardiomegaly_effusion",
            "effusion+edema": "wh_effusion_edema"}

rows = defaultdict(dict)          # (pair, seed, judge, spec) -> {tag: block}
specs, ns = set(), set()
for f in sorted(glob.glob(str(ROOT / "results/sens_*.json"))):
    d = json.load(open(f))
    ns.add(d["n"])
    for s, per_spec in d["judges"].items():
        for spec, blk in per_spec.items():
            specs.add(spec)
            rows[(d["pair"], d["gen_seed"], int(s), spec)][d["tag"]] = blk

if not rows:
    raise SystemExit("no results/sens_*.json found -- run sensitivity_eval.py first")
specs = sorted(specs)
print(f"<!-- sample sizes present: {sorted(ns)} -->\n")


def ci_delta(c_lo, c_hi, o_lo, o_hi):
    """Interval for a difference of two independent percentile intervals."""
    return c_lo - o_hi, c_hi - o_lo


print("## Operating-point sensitivity\n")
print("Control minus withheld at each specificity. `pass` marks a positive "
      "difference whose interval excludes zero.\n")
hdr = ["pair", "seed", "clf"]
for sp in specs:
    hdr += [f"Δ C_real @{float(sp):.0%}", f"Δ C_gen @{float(sp):.0%}"]
print("| " + " | ".join(hdr) + " |")
print("|" + "---|" * len(hdr))

qualify = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for (pair, seed, judge, spec) in sorted(rows):
    pass  # ordering handled below

keys = sorted({(p, sd, j) for (p, sd, j, _) in rows})
for pair, seed, judge in keys:
    cells = [pair if (seed == 0 and judge == 0) else "", str(seed), str(judge)]
    for spec in specs:
        blk = rows.get((pair, seed, judge, spec), {})
        ctrl, wh = blk.get("full"), blk.get(WITHHELD[pair])
        if not ctrl or not wh:
            cells += ["-", "-"]
            continue
        for index in ("C_real", "C_gen"):
            key = "J_AB_ci95"
            dc = ctrl[index] - wh[index]
            # scale the J_AB interval onto the index, which is J_AB / constant
            sc_c = ctrl[index] / max(ctrl["J_AB"], 1e-9)
            sc_w = wh[index] / max(wh["J_AB"], 1e-9)
            lo, hi = ci_delta(ctrl[key][0] * sc_c, ctrl[key][1] * sc_c,
                              wh[key][0] * sc_w, wh[key][1] * sc_w)
            ok = dc > 0 and lo > 0
            qualify[pair][spec][(index, judge)].append(ok)
            fmt = f"{dc:+.2f}" if index == "C_real" else f"{dc:+.3f}"
            cells.append(f"{fmt}{' pass' if ok else ''}")
    print("| " + " | ".join(cells) + " |")

print("\n## Verdict at each operating point\n")
print("| pair | index | " + " | ".join(f"@{float(s):.0%}" for s in specs) + " |")
print("|" + "---|" * (2 + len(specs)))
for pair in sorted(qualify):
    for index in ("C_real", "C_gen"):
        cells = [pair, index]
        for spec in specs:
            per_judge = defaultdict(list)
            for (idx, judge), oks in qualify[pair][spec].items():
                if idx == index:
                    per_judge[judge] = oks
            n_ok = sum(1 for j, oks in per_judge.items()
                       if len(oks) == 3 and all(oks))
            cells.append(f"{n_ok}/3 "
                         f"{'supported' if n_ok >= 2 else 'not supported'}")
        print("| " + " | ".join(cells) + " |")

print("\nThe primary analysis reports 0/3, 1/3, 0/3 and 0/3 at 90% specificity. "
      "If the 90% column above does not reproduce that, the regeneration differs "
      "from the original run and the other columns should not be used.")