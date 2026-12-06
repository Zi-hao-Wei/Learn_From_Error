"""Offline check (no API key needed): imports, data path, split reproduction, result tables."""
import json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiment"))
import run_100_rules as exp
import run_demo as demo
rows = exp.load_rows()
print("rows loaded:", len(rows))
splits = exp.freeze_splits(rows, 20261202, 100, 20, 20)
frozen = json.loads((ROOT / "results" / "frozen_splits.json").read_text(encoding="utf-8"))
for name, vals in splits.items():
    same = [r["id"] for r in vals] == [r["id"] for r in frozen[name]]
    print(f"split {name}: {len(vals)} questions, matches frozen file: {same}")
print("configs:", len(exp.ALL_CONFIGS), "ablation:", exp.ABLATION_CONFIGS, "conditions:", exp.CONDITIONS)
res = json.loads((ROOT / "results" / "current_ablation_results.json").read_text(encoding="utf-8"))
acc = defaultdict(list)
for r in res: acc[(r["config"], r["condition"])].append(r["final_correct"])
for c in exp.ABLATION_CONFIGS:
    vals = [100 * sum(acc[(c, k)]) / len(acc[(c, k)]) for k in exp.CONDITIONS]
    print(c, " ".join(f"{v:5.1f}" for v in vals), f"mean {sum(vals)/len(vals):5.1f}")
