"""Run one real baseline episode through Codex and report token usage per call."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "experiment")); sys.path.insert(0, str(ROOT))
import run_demo as demo
demo.DATA_PATH = ROOT.parent / "data" / "musique_ans_v1.0_dev.jsonl"
import run_100_rules as exp
import codex_backend as cb
RUN = ROOT / "probe_run"
caller = cb.CodexCaller(RUN, "gpt-5.6-luna", "none")
demo.call = caller
rows = {r["id"]: r for r in demo.load_rows()}
splits = json.loads((ROOT.parent / "results" / "frozen_splits.json").read_text(encoding="utf-8"))
row = rows[splits["development"][0]["id"]]
res = exp.run_episode(None, row, "00000", "clean")
print(json.dumps({k: res[k] for k in ("gold_answer", "final_answer", "final_correct")}, ensure_ascii=False))
for f in sorted(RUN.glob("calls/*/*.json")):
    r = json.loads(f.read_text(encoding="utf-8")); print(r["stage"], r["seconds"], r["usage"])
print("TOTAL", caller.tokens)
opt = cb.run_codex("Reply with JSON: one sentence on why held-out evaluation matters.",
                   {"type": "object", "properties": {"s": {"type": "string"}}, "required": ["s"], "additionalProperties": False},
                   "gpt-6.2-astra", "high")
print("ASTRA", opt)
