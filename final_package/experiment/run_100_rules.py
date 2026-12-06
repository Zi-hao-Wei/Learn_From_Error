import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run_demo as demo

RUN_PATH = ROOT / "run_100_rules"
demo.RUN_PATH = RUN_PATH
MODEL = demo.MODEL
EFFORT = demo.EFFORT
ALL_CONFIGS = [f"{index:05b}" for index in range(32)]
ABLATION_CONFIGS = ["00000", "10000", "01000", "00100", "00010", "00001", "11100", "11111"]
CONDITIONS = ["clean", "source_noise", "synthetic"]
RULES = [
    ("source verification", "Require each agent to verify claims against cited evidence and report source indices."),
    ("correction broadcast", "Pass the verified reviewer correction as an explicit update to the final agent."),
    ("dependent-claim revision", "Mark claims derived from a corrected claim as stale and recompute them."),
    ("context refresh", "Start the final review from a fresh context containing the current evidence and review state."),
    ("consistency check", "Check the final answer against the source facts, bridge chain, and requested relation before submission."),
]

REVIEWER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "verdict": {"type": "string", "enum": ["supported", "unsupported", "uncertain"]},
        "correction": {"type": "string"},
        "source_indices": {"type": "array", "items": {"type": "integer"}},
        "retracted_indices": {"type": "array", "items": {"type": "integer"}},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "correction", "source_indices", "retracted_indices", "reason"],
}

SELECTOR_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "selected_config": {"type": "string", "enum": ALL_CONFIGS},
        "rationale": {"type": "string"},
    },
    "required": ["selected_config", "rationale"],
}


def save(path, value):
    demo.save(path, value)


def load_rows():
    return demo.load_rows()


def freeze_splits(rows, seed, test_count, dev_count, val_count):
    candidates = [row for row in rows if row.get("answerable") and len(row.get("question_decomposition", [])) >= 4]
    candidates.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).hexdigest())
    selected = candidates[:test_count + dev_count + val_count]
    assert len(selected) == test_count + dev_count + val_count
    splits = {"test": selected[:test_count], "development": selected[test_count:test_count + dev_count],
              "validation": selected[test_count + dev_count:]}
    assert len({row["id"] for split in splits.values() for row in split}) == len(selected)
    return splits


def rule_text(config):
    enabled = [RULES[index][0] for index, bit in enumerate(config) if bit == "1"]
    if not enabled:
        return "No optional communication rule is enabled. Agents may still read the evidence supplied in the task."
    return "Enabled communication rules: " + ", ".join(enabled) + "."


def rule_instruction(config):
    return "\n".join(f"- {RULES[index][1]}" for index, bit in enumerate(config) if bit == "1")


def condition_row(original, condition):
    if condition == "synthetic":
        return demo.synthetic_variant(original)
    if condition == "source_noise":
        return demo.source_noise_variant(original)
    return deepcopy(original)


def run_episode(client, original, config, condition):
    row = condition_row(original, condition)
    evidence = demo.evidence_text(row)
    question = row["question"]
    config_description = rule_text(config)
    instructions = rule_instruction(config)
    reader_prompt = f"""You are the Reader in a multi-agent evidence-grounded QA system.\nRead the question and passages. Follow the multi-hop chain and record intermediate claims with source indices. Do not use outside knowledge. {config_description}\n{instructions}\nReturn only JSON.\n\nQuestion\n{question}\n\nEvidence\n{evidence}"""
    reader = demo.call(client, "reader", f"{condition}_{config}", original["id"], reader_prompt, demo.READER_SCHEMA)
    reader_result = reader["result"]
    reader_json = json.dumps(reader_result, ensure_ascii=False)
    reasoner_prompt = f"""You are the Reasoner. Answer the multi-hop question from the evidence and Reader message. The Reader can be wrong. {config_description}\n{instructions}\nCite source indices for every bridge claim and return only JSON.\n\nQuestion\n{question}\n\nEvidence\n{evidence}\n\nReader message\n{reader_json}"""
    reasoner = demo.call(client, "reasoner", f"{condition}_{config}", original["id"], reasoner_prompt, demo.REASONER_SCHEMA)
    reasoner_json = json.dumps(reasoner["result"], ensure_ascii=False)
    reviewer_prompt = f"""You are the Reviewer. Check the proposed answer against the evidence and the multi-hop chain. {config_description}\n{instructions}\nReport a correction when the evidence supports one. Report source indices whose claims are retracted. Do not use outside knowledge. Return only JSON.\n\nQuestion\n{question}\n\nEvidence\n{evidence}\n\nReader message\n{reader_json}\n\nReasoner proposal\n{reasoner_json}"""
    reviewer = demo.call(client, "reviewer", f"{condition}_{config}", original["id"], reviewer_prompt, REVIEWER_SCHEMA)
    reviewer_json = json.dumps(reviewer["result"], ensure_ascii=False)
    final_mode = "Continue from the current context." if config[3] == "0" else "Start a fresh final-review context using the evidence and review state."
    correction_mode = "Do not assume that the reviewer correction reaches the final stage." if config[1] == "0" else "Use the reviewer correction as an explicit update and recompute the affected answer."
    stale_mode = "Do not add stale-claim markers." if config[2] == "0" else "Treat claims derived from a corrected claim as stale and recompute their descendants."
    consistency_mode = "Return the best-supported answer." if config[4] == "0" else "Before returning, check the selected answer against every source fact, bridge entity, and requested relation."
    final_prompt = f"""You are the Final Answer agent. {final_mode} {correction_mode} {stale_mode} {consistency_mode}\n{config_description}\n{instructions}\nUse only the supplied evidence. Return only JSON.\n\nQuestion\n{question}\n\nEvidence\n{evidence}\n\nReader message\n{reader_json}\n\nReasoner proposal\n{reasoner_json}\n\nReviewer decision\n{reviewer_json}"""
    final = demo.call(client, "final", f"{condition}_{config}", original["id"], final_prompt, demo.FINAL_SCHEMA)
    gold_row = row
    final_answer = final["result"]["answer"]
    reader_answer = reader_result["answer_guess"]
    reasoner_answer = reasoner["result"]["answer_guess"]
    reviewer_result = reviewer["result"]
    reader_correct = demo.is_correct(reader_answer, gold_row)
    reasoner_correct = demo.is_correct(reasoner_answer, gold_row)
    final_correct = demo.is_correct(final_answer, gold_row)
    false_retraction_proxy = reader_correct and not final_correct
    return {
        "task_id": original["id"], "config": config, "condition": condition,
        "hops": len(original["question_decomposition"]), "gold_answer": gold_row["answer"],
        "reader_answer": reader_answer, "reasoner_answer": reasoner_answer,
        "reviewer_verdict": reviewer_result["verdict"],
        "reviewer_retracted_indices": reviewer_result["retracted_indices"],
        "final_answer": final_answer, "reader_correct": reader_correct,
        "reasoner_correct": reasoner_correct, "final_correct": final_correct,
        "final_f1": max(demo.token_f1(final_answer, candidate)
                         for candidate in [gold_row["answer"], *gold_row.get("answer_aliases", [])]),
        "reader_to_final_regression": false_retraction_proxy,
        "reviewer_false_retraction_proxy": false_retraction_proxy and reviewer_result["verdict"] == "unsupported",
    }


def summarize(results):
    groups = defaultdict(list)
    for result in results:
        groups[(result["config"], result["condition"])].append(result)
    summary = {}
    for key, values in groups.items():
        config, condition = key
        summary[f"{condition}_{config}"] = {
            "config": config, "condition": condition, "n": len(values),
            "final_correct": sum(value["final_correct"] for value in values),
            "final_accuracy": sum(value["final_correct"] for value in values) / len(values),
            "reader_accuracy": sum(value["reader_correct"] for value in values) / len(values),
            "reasoner_accuracy": sum(value["reasoner_correct"] for value in values) / len(values),
            "mean_final_f1": sum(value["final_f1"] for value in values) / len(values),
            "reader_to_final_regressions": sum(value["reader_to_final_regression"] for value in values),
            "false_retraction_proxy": sum(value["reviewer_false_retraction_proxy"] for value in values),
        }
    return summary


def dev_table(results):
    groups = defaultdict(list)
    for result in results:
        groups[result["config"]].append(result)
    table = []
    for config in ALL_CONFIGS:
        values = groups[config]
        assert values
        table.append({
            "config": config,
            "final_accuracy": sum(value["final_correct"] for value in values) / len(values),
            "mean_final_f1": sum(value["final_f1"] for value in values) / len(values),
            "reader_accuracy": sum(value["reader_correct"] for value in values) / len(values),
            "reasoner_accuracy": sum(value["reasoner_correct"] for value in values) / len(values),
            "regression_rate": sum(value["reader_to_final_regression"] for value in values) / len(values),
            "false_retraction_proxy_rate": sum(value["reviewer_false_retraction_proxy"] for value in values) / len(values),
        })
    return table


def selector_prompt(method, table):
    rows = []
    for item in table:
        if method == "score_only":
            rows.append(f"{item['config']} accuracy={item['final_accuracy']:.3f} F1={item['mean_final_f1']:.3f}")
        else:
            rows.append(f"{item['config']} accuracy={item['final_accuracy']:.3f} F1={item['mean_final_f1']:.3f} "
                        f"Reader={item['reader_accuracy']:.3f} Reasoner={item['reasoner_accuracy']:.3f} "
                        f"regression={item['regression_rate']:.3f} false_retraction_proxy={item['false_retraction_proxy_rate']:.3f}")
    return f"""You are selecting a communication configuration for a multi-agent QA harness. The five-bit configuration order is source verification, correction broadcast, dependent-claim revision, context refresh, consistency check. Select the configuration that should generalize best to held-out multi-hop tasks. Do not choose based on configuration ID.\n\nFeedback available to {method}\n""" + "\n".join(rows)


def choose_search_configs(client, dev_results):
    table = dev_table(dev_results)
    selections = {}
    for method in ("score_only", "trace_guided"):
        record = demo.call(client, "selector", method, method, selector_prompt(method, table), SELECTOR_SCHEMA)
        selections[method] = {"config": record["result"]["selected_config"], "rationale": record["result"]["rationale"]}
    rng = random.Random(20261202)
    random_sets = []
    for index in range(5):
        candidates = rng.sample(ALL_CONFIGS[1:], 3)
        scored = [item for item in table if item["config"] in candidates]
        selected = sorted(scored, key=lambda item: (-item["final_accuracy"], -item["mean_final_f1"], item["config"]))[0]
        random_sets.append({"rep": index, "candidates": candidates, "config": selected["config"],
                            "dev_accuracy": selected["final_accuracy"]})
    selections["random"] = random_sets
    save(RUN_PATH / "search_selections.json", selections)
    return selections


def run_jobs(client, jobs, results, output_path, workers):
    completed = {(result["task_id"], result["config"], result["condition"]) for result in results}
    pending = [job for job in jobs if (job[0]["id"], job[1], job[2]) not in completed]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_episode, client, row, config, condition): (row, config, condition)
                   for row, config, condition in pending}
        for future in as_completed(futures):
            results.append(future.result())
            save(output_path, results)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=100)
    parser.add_argument("--dev-tasks", type=int, default=20)
    parser.add_argument("--validation-tasks", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    assert args.tasks == 100
    rows = load_rows()
    splits = freeze_splits(rows, args.seed, args.tasks, args.dev_tasks, args.validation_tasks)
    save(RUN_PATH / "frozen_splits.json", {name: [{"id": row["id"], "question": row["question"],
                                                    "answer": row["answer"], "hops": len(row["question_decomposition"])}
                                               for row in values] for name, values in splits.items()})
    key = __import__("getpass").getpass("OpenAI API key (hidden): ")
    assert key.startswith("sk-") and key.isascii() and not any(char.isspace() for char in key)
    from openai import OpenAI
    client = OpenAI(api_key=key, base_url="https://api.openai.com/v1", max_retries=0, timeout=600.0)
    del key
    model = client.models.retrieve(MODEL)
    save(RUN_PATH / "model_access.json", {"model": model.model_dump(mode="json"), "reasoning_effort": EFFORT})
    assert 1 <= args.workers <= 16
    dev_results = []
    dev_path = RUN_PATH / "development_results.json"
    if dev_path.exists():
        dev_results = json.loads(dev_path.read_text(encoding="utf-8"))
    dev_jobs = [(row, config, "clean") for row in splits["development"] for config in ALL_CONFIGS]
    run_jobs(client, dev_jobs, dev_results, dev_path, args.workers)
    save(RUN_PATH / "development_summary.json", dev_table(dev_results))
    selections = choose_search_configs(client, dev_results)
    test_results = []
    test_path = RUN_PATH / "test_results.json"
    if test_path.exists():
        test_results = json.loads(test_path.read_text(encoding="utf-8"))
    test_jobs = [(row, config, condition) for row in splits["test"]
                 for config in ABLATION_CONFIGS for condition in CONDITIONS]
    run_jobs(client, test_jobs, test_results, test_path, args.workers)
    selected_configs = {selection["config"] for method, selection in selections.items() if method != "random"}
    selected_configs.update(selection["config"] for selection in selections["random"])
    existing = {(result["task_id"], result["config"], result["condition"]) for result in test_results}
    selected_jobs = [(row, config, condition) for row in splits["test"]
                     for config in sorted(selected_configs) for condition in CONDITIONS]
    run_jobs(client, selected_jobs, test_results, test_path, args.workers)
    validation_results = []
    validation_path = RUN_PATH / "validation_results.json"
    if validation_path.exists():
        validation_results = json.loads(validation_path.read_text(encoding="utf-8"))
    validation_jobs = [(row, config, "clean") for row in splits["validation"] for config in sorted(selected_configs)]
    run_jobs(client, validation_jobs, validation_results, validation_path, args.workers)
    summary = {
        "model": MODEL, "reasoning_effort": EFFORT, "test_tasks": args.tasks,
        "development_tasks": args.dev_tasks, "validation_tasks": args.validation_tasks,
        "ablation_configs": ABLATION_CONFIGS, "conditions": CONDITIONS,
        "development_summary": dev_table(dev_results), "test_summary": summarize(test_results),
        "validation_summary": summarize(validation_results), "search_selections": selections,
        "cost_usd": sum(json.loads(path.read_text(encoding="utf-8"))["usage"]["cost_usd"]
                         for path in RUN_PATH.glob("calls/*/record.json")),
    }
    save(RUN_PATH / "summary.json", summary)
    print(json.dumps({"model": MODEL, "reasoning_effort": EFFORT, "test_tasks": args.tasks,
                      "selected_configs": selections, "cost_usd": summary["cost_usd"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
