"""Offline: v2 episode prompts == v1 prompts for plain bit configs; custom rules only append text."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run_v2 as v2
rows = {r["id"]: r for r in v2.demo.load_rows()}
row = rows[json.loads((v2.PKG / "results" / "frozen_splits.json").read_text())["test"][0]["id"]]
fake = {"reader": {"answer_guess": "x", "claims": ["c"], "source_indices": [1], "confidence": 0.5},
        "reasoner": {"answer_guess": "x", "claims": ["c"], "source_indices": [1]},
        "reviewer": {"verdict": "supported", "correction": "", "source_indices": [], "retracted_indices": [], "reason": "r"},
        "final": {"answer": "x", "source_indices": [], "confidence": 0.5}}
def rec(store):
    def f(client, stage, cond, tid, prompt, schema, **kw):
        store.append(prompt); return {"result": fake[stage]}
    return f
ok = True
for bits in ["00000", "10101", "11111"]:
    for cond in v2.CONDITIONS:
        a, b = [], []
        v2.demo.call = rec(a); v2.exp.run_episode(None, row, bits, cond)
        v2.caller = rec(b); v2.run_episode(row, v2.make_candidate(bits), cond)
        ok &= a == b
print("plain configs identical:", ok)
c = []; v2.caller = rec(c)
v2.run_episode(row, v2.make_candidate("00001", [{"agent": "final", "text": "Test rule."}, {"agent": "all", "text": "Rule all."}]), "clean")
print([("Test rule." in p, "Rule all." in p) for p in c])
