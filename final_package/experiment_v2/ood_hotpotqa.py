"""Out-of-distribution check: apply the frozen v2 rules, unchanged, to 100 HotpotQA questions.

- Source: HotpotQA distractor validation set (hotpotqa/hotpot_qa on Hugging Face, parquet).
- Conversion to the MuSiQue schema used by the harness: each context paragraph becomes
  {idx, title, paragraph_text, is_supporting}; is_supporting = title appears in supporting_facts.
- Selection (fixed before any model call): drop yes/no answers (the source-noise transform needs a
  value to replace), sort by sha256("20261208:" + id), take the first 100.
- Conditions and scoring are identical to the MuSiQue experiment (clean / source_noise / synthetic).
- Configurations: Baseline 00000, best single rule 10000, frozen written rules 10101+f882627f.

Usage: python experiment_v2/ood_hotpotqa.py --parquet <path> [--workers 6] [--n 100]
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run_v2 as v2  # noqa: E402
import codex_backend as cb  # noqa: E402

SEED = "20261208"
OUT = ROOT / "run_ood_hotpotqa"


def convert(rec):
    titles = list(rec["context"]["title"])
    sents = list(rec["context"]["sentences"])
    support = set(rec["supporting_facts"]["title"])
    paragraphs = [{"idx": i, "title": t, "paragraph_text": " ".join(s).strip(), "is_supporting": t in support}
                  for i, (t, s) in enumerate(zip(titles, sents))]
    return {"id": rec["id"], "question": rec["question"], "answer": rec["answer"], "answer_aliases": [],
            "answerable": True, "question_decomposition": [{}] * (2 if rec["type"] == "bridge" else 2),
            "paragraphs": paragraphs, "hotpot_type": rec["type"], "hotpot_level": rec["level"]}


def select(parquet, n):
    import pyarrow.parquet as pq
    table = pq.read_table(parquet).to_pylist()
    pool = [r for r in table if r["answer"].strip().lower() not in ("yes", "no")
            and any(t in set(r["supporting_facts"]["title"]) for t in r["context"]["title"])]
    pool.sort(key=lambda r: hashlib.sha256(f"{SEED}:{r['id']}".encode()).hexdigest())
    return [convert(r) for r in pool[:n]], len(table), len(pool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data_path = OUT / "hotpotqa_ood100.jsonl"
    if data_path.exists():
        rows = [json.loads(l) for l in data_path.read_text(encoding="utf-8").splitlines()]
        total = pooled = None
    else:
        rows, total, pooled = select(args.parquet, args.n)
        data_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    v2.RUN = OUT
    v2.LOG = OUT / "progress.log"
    v2.caller = cb.CodexCaller(OUT, v2.AGENT_MODEL, v2.AGENT_EFFORT, log_path=v2.LOG)
    v2.pool = ThreadPoolExecutor(max_workers=args.workers)
    by_id = {r["id"]: r for r in rows}
    evaluator = v2.Evaluator(by_id, {"test": [{"id": r["id"]} for r in rows]})
    frozen = json.loads((ROOT / "run_v2" / "candidates.json").read_text(encoding="utf-8"))["10101+f882627f"]
    cands = [v2.make_candidate("00000"), v2.make_candidate("10000"), frozen]
    v2.log(f"OOD HotpotQA: {len(rows)} questions (pool {pooled} of {total}); types="
           f"{sum(r['hotpot_type'] == 'bridge' for r in rows)} bridge / {sum(r['hotpot_type'] == 'comparison' for r in rows)} comparison")
    with ThreadPoolExecutor(max_workers=len(cands)) as tp:
        results = dict(zip([c["id"] for c in cands], tp.map(lambda c: evaluator.evaluate("test", c), cands)))
    base = results["00000"]
    summary = {"benchmark": "HotpotQA distractor validation", "n_questions": len(rows), "seed": SEED,
               "agent_model": v2.AGENT_MODEL, "results": {}}
    lines = ["# OOD check: frozen rules on 100 HotpotQA questions", "",
             "Rules were frozen on MuSiQue and applied without any change. 100 questions × 3 conditions = 300 runs each.", "",
             "| Rules | Clean | Source-noise | Anonymized | Mean | Δ vs Baseline [95% CI] | W/L | sign p | Final refusals* |",
             "|---|---:|---:|---:|---:|---|---|---:|---:|"]
    import re
    abst = re.compile(r"(insufficient|cannot|not (be )?determin|does not (establish|state|specify|identify|provide|show)|unknown|no (answer|evidence|information)|not (stated|specified|provided|mentioned|established)|unable|unclear|^none$)", re.I)
    for cid in ["00000", "10000", frozen["id"]]:
        res = results[cid]
        m = v2.metrics(res)
        pr = v2.paired(res, base) if cid != "00000" else None
        refusals = sum(1 for r in res if (not r["final_answer"].strip()) or abst.search(r["final_answer"]))
        summary["results"][cid] = {"metrics": m, "vs_baseline": pr, "refusals": refusals}
        bc = m["by_condition"]
        delta = "—" if pr is None else f"{100 * pr['diff']:+.1f} [{100 * pr['ci95'][0]:+.1f}, {100 * pr['ci95'][1]:+.1f}]"
        name = {"00000": "Baseline `00000`", "10000": "Best single rule `10000`"}.get(cid, f"Written rules `{cid}`")
        lines.append(f"| {name} | {100 * bc['clean']:.1f}% | {100 * bc['source_noise']:.1f}% | {100 * bc['synthetic']:.1f}% | "
                     f"{100 * m['acc']:.1f}% | {delta} | {'—' if pr is None else str(pr['wins']) + '/' + str(pr['losses'])} | "
                     f"{'—' if pr is None else format(pr['sign_p'], '.3f')} | {refusals} |")
    lines += ["", "*Refusals: final answers such as “cannot be determined” / “insufficient evidence” (regex count)."]
    v2.save(OUT / "summary_ood.json", summary)
    (OUT / "report_ood.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    v2.log(f"OOD DONE tokens={v2.caller.tokens}")
    v2.pool.shutdown()


if __name__ == "__main__":
    main()
