"""Print the structure of one eval JSON so the bootstrap can be written against it.

Run:  python scripts/inspect_eval.py
Paste the whole output back into the chat.
"""

import glob
import json

files = sorted(glob.glob("results/eval_*.json"))
print(f"{len(files)} eval files")
print("first 6 names:")
for f in files[:6]:
    print("  ", f)

if not files:
    raise SystemExit("no eval files found")


def walk(obj, prefix="", depth=0):
    pad = "  " * depth
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, dict):
                print(f"{pad}{k}: dict({len(v)}) keys={list(v)[:8]}")
                if depth < 3:
                    walk(v, prefix + k + ".", depth + 1)
            elif isinstance(v, list):
                head = v[:4]
                print(f"{pad}{k}: list(len={len(v)}) head={head}")
            else:
                print(f"{pad}{k}: {type(v).__name__} = {v}")


print(f"\n==== structure of {files[0]} ====")
with open(files[0]) as fh:
    walk(json.load(fh))