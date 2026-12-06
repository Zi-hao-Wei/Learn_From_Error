"""Small-scale v2 experiment: rule-selection / rule-rewriting search run through local Codex.

Agents (Reader, Reasoner, Reviewer, Final): gpt-5.6-luna, reasoning effort none (same as v1).
Optimizer (score-only / trace-guided search): gpt-6.2-astra, reasoning effort high.

Splits (from results/frozen_splits.json, nothing new is sampled):
  development = v1 development (20) + first 10 of v1 validation  -> 30 questions x 3 conditions
  test        = v1 test (100)                                     -> 100 questions x 3 conditions

Every selection method gets the same development budget (BUDGET candidate evaluations, the
baseline included) and must record its final choice before any test episode is run.

Usage:  python experiment_v2/run_v2.py [--workers 6] [--budget 6] [--phase all|dev|test|report]
"""
import argparse
import hashlib
import json
import math
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = ROOT.parent
sys.path.insert(0, str(PKG / "experiment"))
sys.path.insert(0, str(ROOT))
import run_demo as demo  # noqa: E402

demo.DATA_PATH = PKG / "data" / "musique_ans_v1.0_dev.jsonl"
import run_100_rules as exp  # noqa: E402
import codex_backend as cb  # noqa: E402

RUN = ROOT / "run_v2"
LOG = RUN / "progress.log"
AGENT_MODEL, AGENT_EFFORT = "gpt-5.6-luna", "none"
OPT_MODEL, OPT_EFFORT = "gpt-6.2-astra", "high"
CONDITIONS = exp.CONDITIONS
ALL_CONFIGS = exp.ALL_CONFIGS
AGENTS = ["reader", "reasoner", "reviewer", "final", "all"]
MAX_RULES, MAX_RULE_CHARS = 3, 400

caller = None
pool = None


def now():
    return datetime.now(timezone.utc).isoformat()


def log(msg):
    cb.log(msg, LOG)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


# --------------------------------------------------------------------------- candidates
def make_candidate(bits, rules=None):
    rules = [{"agent": r["agent"], "text": " ".join(r["text"].split())[:MAX_RULE_CHARS]}
             for r in (rules or []) if r.get("text", "").strip() and r.get("agent") in AGENTS][:MAX_RULES]
    cid = bits if not rules else bits + "+" + hashlib.sha256(
        json.dumps(rules, sort_keys=True).encode()).hexdigest()[:8]
    return {"id": cid, "bits": bits, "rules": rules}


def describe_candidate(c):
    names = [exp.RULES[i][0] for i, b in enumerate(c["bits"]) if b == "1"] or ["none"]
    text = f"{c['id']}: built-in rules = {', '.join(names)}"
    for r in c["rules"]:
        text += f"\n    custom rule for {r['agent']}: {r['text']}"
    return text


# --------------------------------------------------------------------------- episode
def extra_for(cand, agent):
    lines = [r["text"] for r in cand["rules"] if r["agent"] in (agent, "all")]
    return ("\nAdditional communication rules:\n" + "\n".join(f"- {t}" for t in lines)) if lines else ""


def run_episode(original, cand, condition):
    """Identical prompts to experiment/run_100_rules.run_episode when cand has no custom rules."""
    config = cand["bits"]
    row = exp.condition_row(original, condition)
    evidence = demo.evidence_text(row)
    question = row["question"]
    config_description = exp.rule_text(config)
    instructions = exp.rule_instruction(config)
    tag = f"{condition}_{cand['id']}"
    ins = {a: instructions + extra_for(cand, a) for a in AGENTS[:4]}
    reader_prompt = f"""You are the Reader in a multi-agent evidence-grounded QA system.\nRead the question and passages. Follow the multi-hop chain and record intermediate claims with source indices. Do not use outside knowledge. {config_description}\n{ins['reader']}\nReturn only JSON.\n\nQuestion\n{question}\n\nEvidence\n{evidence}"""
    reader = caller(None, "reader", tag, original["id"], reader_prompt, demo.READER_SCHEMA)
    reader_result = reader["result"]
    reader_json = json.dumps(reader_result, ensure_ascii=False)
    reasoner_prompt = f"""You are the Reasoner. Answer the multi-hop question from the evidence and Reader message. The Reader can be wrong. {config_description}\n{ins['reasoner']}\nCite source indices for every bridge claim and return only JSON.\n\nQuestion\n{question}\n\nEvidence\n{evidence}\n\nReader message\n{reader_json}"""
    reasoner = caller(None, "reasoner", tag, original["id"], reasoner_prompt, demo.REASONER_SCHEMA)
    reasoner_json = json.dumps(reasoner["result"], ensure_ascii=False)
    reviewer_prompt = f"""You are the Reviewer. Check the proposed answer against the evidence and the multi-hop chain. {config_description}\n{ins['reviewer']}\nReport a correction when the evidence supports one. Report source indices whose claims are retracted. Do not use outside knowledge. Return only JSON.\n\nQuestion\n{question}\n\nEvidence\n{evidence}\n\nReader message\n{reader_json}\n\nReasoner proposal\n{reasoner_json}"""
    reviewer = caller(None, "reviewer", tag, original["id"], reviewer_prompt, exp.REVIEWER_SCHEMA)
    reviewer_json = json.dumps(reviewer["result"], ensure_ascii=False)
    final_mode = "Continue from the current context." if config[3] == "0" else "Start a fresh final-review context using the evidence and review state."
    correction_mode = "Do not assume that the reviewer correction reaches the final stage." if config[1] == "0" else "Use the reviewer correction as an explicit update and recompute the affected answer."
    stale_mode = "Do not add stale-claim markers." if config[2] == "0" else "Treat claims derived from a corrected claim as stale and recompute their descendants."
    consistency_mode = "Return the best-supported answer." if config[4] == "0" else "Before returning, check the selected answer against every source fact, bridge entity, and requested relation."
    final_prompt = f"""You are the Final Answer agent. {final_mode} {correction_mode} {stale_mode} {consistency_mode}\n{config_description}\n{ins['final']}\nUse only the supplied evidence. Return only JSON.\n\nQuestion\n{question}\n\nEvidence\n{evidence}\n\nReader message\n{reader_json}\n\nReasoner proposal\n{reasoner_json}\n\nReviewer decision\n{reviewer_json}"""
    final = caller(None, "final", tag, original["id"], final_prompt, demo.FINAL_SCHEMA)
    final_answer = final["result"]["answer"]
    reader_correct = demo.is_correct(reader_result["answer_guess"], row)
    reasoner_correct = demo.is_correct(reasoner["result"]["answer_guess"], row)
    final_correct = demo.is_correct(final_answer, row)
    regression = reader_correct and not final_correct
    rv = reviewer["result"]
    return {
        "task_id": original["id"], "config": cand["id"], "condition": condition,
        "hops": len(original["question_decomposition"]), "gold_answer": row["answer"],
        "reader_answer": reader_result["answer_guess"], "reasoner_answer": reasoner["result"]["answer_guess"],
        "reviewer_verdict": rv["verdict"], "reviewer_retracted_indices": rv["retracted_indices"],
        "final_answer": final_answer, "reader_correct": reader_correct, "reasoner_correct": reasoner_correct,
        "final_correct": final_correct,
        "final_f1": max(demo.token_f1(final_answer, c) for c in [row["answer"], *row.get("answer_aliases", [])]),
        "reader_to_final_regression": regression,
        "reviewer_false_retraction_proxy": regression and rv["verdict"] == "unsupported",
        "trace": {"question": question,
                  "reader_claims": [c[:220] for c in reader_result["claims"][:5]],
                  "reasoner_claims": [c[:220] for c in reasoner["result"]["claims"][:5]],
                  "reviewer_correction": rv["correction"][:300], "reviewer_reason": rv["reason"][:400]},
    }


# --------------------------------------------------------------------------- evaluation
class Evaluator:
    def __init__(self, rows, splits):
        self.rows, self.splits = rows, splits
        self.lock = threading.Lock()
        self.key_locks = {}
        self.registry_path = RUN / "candidates.json"
        self.registry = load(self.registry_path, {})

    def register(self, cand):
        with self.lock:
            self.registry[cand["id"]] = cand
            save(self.registry_path, self.registry)

    def evaluate(self, split, cand):
        self.register(cand)
        path = RUN / "episodes" / split / f"{cand['id']}.json"
        with self.lock:
            klock = self.key_locks.setdefault((split, cand["id"]), threading.Lock())
        with klock:
            if path.exists():
                return load(path)
            jobs = [(self.rows[item["id"]], cand, cond) for item in self.splits[split] for cond in CONDITIONS]
            t0 = time.time()
            log(f"start {split} {cand['id']} ({len(jobs)} episodes)")
            results = list(pool.map(lambda job: run_episode(*job), jobs))
            save(path, results)
            m = metrics(results)
            log(f"done  {split} {cand['id']} acc={m['acc']:.3f} by_cond={m['by_condition']} "
                f"({time.time() - t0:.0f}s) tokens={caller.tokens}")
            return results


def metrics(results):
    n = len(results)
    out = {"n": n, "acc": sum(r["final_correct"] for r in results) / n,
           "f1": sum(r["final_f1"] for r in results) / n,
           "reader_acc": sum(r["reader_correct"] for r in results) / n,
           "reasoner_acc": sum(r["reasoner_correct"] for r in results) / n,
           "regression": sum(r["reader_to_final_regression"] for r in results) / n,
           "false_retraction": sum(r["reviewer_false_retraction_proxy"] for r in results) / n,
           "by_condition": {}}
    for cond in CONDITIONS:
        sub = [r for r in results if r["condition"] == cond]
        out["by_condition"][cond] = round(sum(r["final_correct"] for r in sub) / len(sub), 3)
    return out


def best_by_score(evaluated):
    return sorted(evaluated, key=lambda x: (-x[1]["acc"], -x[1]["f1"], x[0]["id"]))[0][0]


# --------------------------------------------------------------------------- optimizer prompts
HARNESS = """You are optimizing the communication protocol of a four-agent question-answering harness.
Agents run in a fixed order: Reader -> Reasoner -> Reviewer -> Final Answer. Each agent sees the question and all
evidence passages plus the previous agents' JSON messages, and the Final Answer agent's answer is scored against gold.
The task model is small and fast (no extended reasoning). Questions are MuSiQue multi-hop (4-hop) questions.

Five built-in optional rules (a configuration is a five-bit string in this order):
""" + "\n".join(f"  bit {i + 1}: {name} - {text}" for i, (name, text) in enumerate(exp.RULES)) + """

Each candidate is evaluated on the same development questions under three conditions:
  clean        - unmodified passages
  source_noise - one supporting passage carries a wrong value or an inconsistent archival note
  synthetic    - entity titles are replaced by anonymous ids (Entity_001 ...), so memorized knowledge cannot help
Development evaluation: 30 questions x 3 conditions = 90 episodes per candidate. Accuracy differences below about
5 points overall (or 10 points within one condition) are within noise. The final choice is evaluated on a larger,
separate held-out test set, so prefer protocols that should generalize, not ones that fit noise."""

SCORE_SCHEMA = {"type": "object", "additionalProperties": False,
                "properties": {"bits": {"type": "string", "enum": ALL_CONFIGS}, "rationale": {"type": "string"}},
                "required": ["bits", "rationale"]}
REWRITE_SCHEMA = {"type": "object", "additionalProperties": False,
                  "properties": {"analysis": {"type": "string"},
                                 "bits": {"type": "string", "enum": ALL_CONFIGS},
                                 "rules": {"type": "array", "items": {
                                     "type": "object", "additionalProperties": False,
                                     "properties": {"agent": {"type": "string", "enum": AGENTS},
                                                    "text": {"type": "string"}},
                                     "required": ["agent", "text"]}},
                                 "rationale": {"type": "string"}},
                  "required": ["analysis", "bits", "rules", "rationale"]}


def table_lines(evaluated, mode):
    lines = []
    for cand, m in evaluated:
        if mode == "score_only":
            lines.append(f"- {cand['id']}: accuracy={m['acc']:.3f} F1={m['f1']:.3f}")
        else:
            lines.append(f"- {describe_candidate(cand)}\n    accuracy={m['acc']:.3f} F1={m['f1']:.3f} "
                         f"by_condition={m['by_condition']} reader_acc={m['reader_acc']:.3f} "
                         f"reasoner_acc={m['reasoner_acc']:.3f} reader_to_final_regression={m['regression']:.3f} "
                         f"false_retraction_proxy={m['false_retraction']:.3f}")
    return "\n".join(lines)


def failure_traces(evaluated, results_by_id, k=8):
    """Failed episodes of the best and the most recent candidate; regressions first."""
    picks, seen = [], set()
    best = best_by_score(evaluated)
    for cand in [best, evaluated[-1][0]]:
        res = results_by_id[cand["id"]]
        failed = [r for r in res if not r["final_correct"]]
        failed.sort(key=lambda r: (not r["reader_to_final_regression"], not r["reasoner_correct"],
                                   hashlib.md5((r["task_id"] + r["condition"]).encode()).hexdigest()))
        for r in failed:
            key = (cand["id"], r["task_id"], r["condition"])
            if key not in seen and sum(1 for p in picks if p["config"] == cand["id"]) < k // 2:
                seen.add(key)
                picks.append(r)
    blocks = []
    for r in picks:
        t = r["trace"]
        blocks.append(
            f"[candidate {r['config']} | condition {r['condition']}] Q: {t['question']}\n"
            f"  gold: {r['gold_answer']}\n"
            f"  Reader answer: {r['reader_answer']} (correct={r['reader_correct']}); claims: {t['reader_claims']}\n"
            f"  Reasoner answer: {r['reasoner_answer']} (correct={r['reasoner_correct']}); claims: {t['reasoner_claims']}\n"
            f"  Reviewer verdict: {r['reviewer_verdict']}; correction: {t['reviewer_correction']!r}; reason: {t['reviewer_reason']}\n"
            f"  Final answer: {r['final_answer']}")
    return "\n\n".join(blocks)


def propose_prompt(mode, evaluated, results_by_id, remaining, rejected):
    tried = ", ".join(c["id"] for c, _ in evaluated)
    if mode == "score_only":
        body = (f"{HARNESS}\n\nFeedback available to you: final accuracy and F1 only.\n"
                f"Evaluated so far:\n{table_lines(evaluated, mode)}\n\n"
                f"Remaining development evaluations: {remaining}. Propose ONE new five-bit configuration to evaluate "
                f"next (not one of: {tried}). Choose it to learn the most about which protocol generalizes best.")
    else:
        body = (f"{HARNESS}\n\nYou may (a) choose any five-bit configuration and (b) add up to {MAX_RULES} custom "
                f"rules. A custom rule is one short instruction (max 50 words) appended to the prompt of one agent "
                f"(reader, reasoner, reviewer, final) or all agents. Custom rules must be general communication or "
                f"verification procedures: never mention specific entities, questions, answers, or datasets.\n\n"
                f"Evaluated so far (with intermediate trajectory metrics):\n{table_lines(evaluated, mode)}\n\n"
                f"Failure trajectories (where the error entered, propagated, or was wrongly corrected):\n"
                f"{failure_traces(evaluated, results_by_id)}\n\n"
                f"Remaining development evaluations: {remaining}. First write a brief analysis of the failure stages, "
                f"then propose ONE new candidate (bits + custom rules) that is not identical to an evaluated one.")
    if rejected:
        body += f"\n\nYour previous proposal {rejected} was already evaluated; propose something different."
    return body + "\nReturn only JSON."


def select_prompt(mode, evaluated, results_by_id):
    extra = "" if mode == "score_only" else (
        "\n\nFailure trajectories:\n" + failure_traces(evaluated, results_by_id))
    return (f"{HARNESS}\n\nThe development budget is spent. Evaluated candidates:\n{table_lines(evaluated, mode)}"
            f"{extra}\n\nSelect the ONE evaluated candidate that should achieve the highest final-answer accuracy "
            f"on the held-out test set. Return only JSON.")


# --------------------------------------------------------------------------- methods
def method_fixed(name, evaluator, cands):
    evaluated = [(c, metrics(evaluator.evaluate("development", c))) for c in cands]
    chosen = best_by_score(evaluated)
    return {"method": name, "evaluated": [c["id"] for c, _ in evaluated], "selected": chosen["id"],
            "selection_rule": "highest dev accuracy, ties by F1"}


def method_llm(mode, evaluator, budget):
    base = make_candidate("00000")
    evaluated = [(base, metrics(evaluator.evaluate("development", base)))]
    results_by_id = {base["id"]: load(RUN / "episodes" / "development" / f"{base['id']}.json")}
    history = []
    for rnd in range(1, budget):
        rejected, cand = None, None
        for attempt in range(3):
            prompt = propose_prompt(mode, evaluated, results_by_id, budget - rnd, rejected)
            rec = caller(None, "optimizer", mode, f"round{rnd}_try{attempt}", prompt,
                         SCORE_SCHEMA if mode == "score_only" else REWRITE_SCHEMA, model=OPT_MODEL, effort=OPT_EFFORT)
            out = rec["result"]
            cand = make_candidate(out["bits"], out.get("rules"))
            history.append({"round": rnd, "attempt": attempt, "proposal": out, "candidate": cand["id"]})
            if cand["id"] not in {c["id"] for c, _ in evaluated}:
                break
            rejected, cand = cand["id"], None
        if cand is None:
            log(f"{mode}: round {rnd} produced only duplicates; stopping early")
            break
        log(f"{mode}: round {rnd} -> {describe_candidate(cand)}")
        res = evaluator.evaluate("development", cand)
        results_by_id[cand["id"]] = res
        evaluated.append((cand, metrics(res)))
    ids = [c["id"] for c, _ in evaluated]
    schema = {"type": "object", "additionalProperties": False,
              "properties": {"selected_id": {"type": "string", "enum": ids}, "rationale": {"type": "string"}},
              "required": ["selected_id", "rationale"]}
    rec = caller(None, "optimizer", mode, "final_selection", select_prompt(mode, evaluated, results_by_id), schema,
                 model=OPT_MODEL, effort=OPT_EFFORT)
    return {"method": f"llm_{mode}", "evaluated": ids, "selected": rec["result"]["selected_id"],
            "selection_rationale": rec["result"]["rationale"], "history": history,
            "dev_argmax": best_by_score(evaluated)["id"]}


# --------------------------------------------------------------------------- stats / report
def paired(results_a, results_b, seed=0, reps=4000):
    a = {(r["task_id"], r["condition"]): r["final_correct"] for r in results_a}
    b = {(r["task_id"], r["condition"]): r["final_correct"] for r in results_b}
    keys = sorted(a)
    wins = sum(1 for k in keys if a[k] and not b[k])
    losses = sum(1 for k in keys if b[k] and not a[k])
    by_task = defaultdict(list)
    for k in keys:
        by_task[k[0]].append(a[k] - b[k])
    tasks = sorted(by_task)
    rng = random.Random(seed)
    boots = []
    for _ in range(reps):
        vals = [v for t in rng.choices(tasks, k=len(tasks)) for v in by_task[t]]
        boots.append(sum(vals) / len(vals))
    boots.sort()
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.0
    diff = (sum(a.values()) - sum(b.values())) / len(keys)
    return {"diff": diff, "ci95": [boots[int(0.025 * reps)], boots[int(0.975 * reps) - 1]],
            "wins": wins, "losses": losses, "sign_p": p}


def report(evaluator):
    sel = load(RUN / "selections.json")
    registry = evaluator.registry
    test_ids = sorted({"00000", "00001", *[s["selected"] for s in sel.values()]})
    base = load(RUN / "episodes" / "test" / "00000.json")
    rows = {}
    for cid in test_ids:
        res = load(RUN / "episodes" / "test" / f"{cid}.json")
        dev = load(RUN / "episodes" / "development" / f"{cid}.json")
        rows[cid] = {"test": metrics(res), "dev": metrics(dev) if dev else None,
                     "vs_baseline": paired(res, base) if cid != "00000" else None,
                     "selected_by": [m for m, s in sel.items() if s["selected"] == cid]}
    summary = {"generated_at": now(), "agent_model": AGENT_MODEL, "agent_effort": AGENT_EFFORT,
               "optimizer_model": OPT_MODEL, "optimizer_effort": OPT_EFFORT, "selections": sel,
               "candidates": {cid: registry.get(cid) for cid in test_ids}, "results": rows}
    save(RUN / "summary.json", summary)
    md = ["# v2 small-scale results (Codex backend)", "",
          f"Agents: {AGENT_MODEL} (effort {AGENT_EFFORT}); optimizer: {OPT_MODEL} (effort {OPT_EFFORT}).",
          "Dev: 30 questions x 3 conditions; test: 100 questions x 3 conditions.", "",
          "| Candidate | Selected by | Dev acc | Test clean | Test source-noise | Test synthetic | Test mean | Δ vs baseline [95% CI] | W/L | sign p |",
          "|---|---|---:|---:|---:|---:|---:|---|---|---:|"]
    for cid, r in sorted(rows.items(), key=lambda kv: -kv[1]["test"]["acc"]):
        t, v = r["test"], r["vs_baseline"]
        bc = t["by_condition"]
        delta = "—" if v is None else f"{100 * v['diff']:+.1f} [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]"
        md.append(f"| `{cid}` | {', '.join(r['selected_by']) or '(reference)'} | "
                  f"{100 * r['dev']['acc']:.1f}% | {100 * bc['clean']:.1f}% | {100 * bc['source_noise']:.1f}% | "
                  f"{100 * bc['synthetic']:.1f}% | {100 * t['acc']:.1f}% | {delta} | "
                  f"{'—' if v is None else str(v['wins']) + '/' + str(v['losses'])} | "
                  f"{'—' if v is None else format(v['sign_p'], '.3f')} |")
    md += ["", "## Selected candidates", ""]
    for m, s in sel.items():
        md.append(f"- **{m}** → `{s['selected']}`  ")
        md.append("  " + describe_candidate(registry[s["selected"]]).replace("\n", "  \n  "))
    (RUN / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("report written")


# --------------------------------------------------------------------------- main
def main():
    global caller, pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget", type=int, default=6)
    ap.add_argument("--phase", default="all", choices=["all", "dev", "test", "report"])
    args = ap.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    caller = cb.CodexCaller(RUN, AGENT_MODEL, AGENT_EFFORT, log_path=LOG)
    pool = ThreadPoolExecutor(max_workers=args.workers)
    rows = {r["id"]: r for r in demo.load_rows()}
    v1 = load(PKG / "results" / "frozen_splits.json")
    splits = {"development": v1["development"] + v1["validation"][:10], "test": v1["test"]}
    save(RUN / "splits.json", {k: [x["id"] for x in v] for k, v in splits.items()})
    evaluator = Evaluator(rows, splits)
    log(f"codex={cb.CODEX} workers={args.workers} budget={args.budget} phase={args.phase}")

    if args.phase in ("all", "dev"):
        rng = random.Random(20261205)
        random_cands = [make_candidate(b) for b in rng.sample(ALL_CONFIGS[1:], args.budget - 1)]
        singles = [make_candidate(b) for b in ["10000", "01000", "00100", "00010", "00001"]][:args.budget - 1]
        base = make_candidate("00000")
        tasks = {
            "greedy_single_rule": lambda: method_fixed("greedy_single_rule", evaluator, [base, *singles]),
            "random": lambda: method_fixed("random", evaluator, [base, *random_cands]),
            "llm_score_only": lambda: method_llm("score_only", evaluator, args.budget),
            "llm_trace_rewrite": lambda: method_llm("trace_rewrite", evaluator, args.budget),
        }
        sel = load(RUN / "selections.json", {})
        with ThreadPoolExecutor(max_workers=len(tasks)) as mpool:
            futures = {name: mpool.submit(fn) for name, fn in tasks.items() if name not in sel}
            for name, fut in futures.items():
                sel[name] = fut.result()
                save(RUN / "selections.json", sel)
                log(f"SELECTION {name}: {sel[name]['selected']}")
        log("development phase complete; selections frozen before test")

    if args.phase in ("all", "test"):
        sel = load(RUN / "selections.json")
        test_ids = sorted({"00000", "00001", *[s["selected"] for s in sel.values()]})
        with ThreadPoolExecutor(max_workers=len(test_ids)) as tpool:
            list(tpool.map(lambda cid: evaluator.evaluate("test", evaluator.registry.get(cid) or make_candidate(cid)),
                           test_ids))
        log("test phase complete")

    report(evaluator)
    log(f"ALL DONE tokens={caller.tokens}")
    pool.shutdown()


if __name__ == "__main__":
    main()
