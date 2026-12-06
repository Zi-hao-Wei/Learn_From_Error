import argparse
from copy import deepcopy
from datetime import datetime, timezone
import getpass
import hashlib
import json
from pathlib import Path
import re
import string

from openai import OpenAI

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "musique_ans_v1.0_dev.jsonl"
RUN_PATH = ROOT / "run"
MODEL = "gpt-5.6-luna"
EFFORT = "none"
INPUT_RATE = 0.20 / 1_000_000
CACHED_INPUT_RATE = 0.02 / 1_000_000
OUTPUT_RATE = 1.20 / 1_000_000

READER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "answer_guess": {"type": "string"},
        "claims": {"type": "array", "items": {"type": "string"}},
        "source_indices": {"type": "array", "items": {"type": "integer"}},
        "confidence": {"type": "number"},
    },
    "required": ["answer_guess", "claims", "source_indices", "confidence"],
}

REASONER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "answer_guess": {"type": "string"},
        "claims": {"type": "array", "items": {"type": "string"}},
        "source_indices": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answer_guess", "claims", "source_indices"],
}

REVIEWER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "verdict": {"type": "string", "enum": ["supported", "unsupported", "uncertain"]},
        "correction": {"type": "string"},
        "source_indices": {"type": "array", "items": {"type": "integer"}},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "correction", "source_indices", "reason"],
}

FINAL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "answer": {"type": "string"},
        "source_indices": {"type": "array", "items": {"type": "integer"}},
        "confidence": {"type": "number"},
    },
    "required": ["answer", "source_indices", "confidence"],
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalize(text):
    lowered = text.casefold().translate(str.maketrans("", "", string.punctuation))
    return " ".join(lowered.split())


def token_f1(prediction, gold):
    predicted = normalize(prediction).split()
    expected = normalize(gold).split()
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum(min(predicted.count(token), expected.count(token)) for token in set(predicted))
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def is_correct(prediction, row):
    candidates = [row["answer"], *row.get("answer_aliases", [])]
    return any(normalize(prediction) == normalize(candidate) or token_f1(prediction, candidate) >= 0.8
               for candidate in candidates)


def load_rows():
    return [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines()]


def select_rows(rows, count, seed):
    candidates = [row for row in rows if row.get("answerable") and len(row.get("question_decomposition", [])) >= 4]
    candidates.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).hexdigest())
    selected = candidates[:count]
    assert len(selected) == count
    assert len({row["id"] for row in selected}) == count
    return selected


def replace_titles(text, mapping):
    for title in sorted(mapping, key=len, reverse=True):
        text = re.sub(re.escape(title), mapping[title], text, flags=re.IGNORECASE)
    return text


def synthetic_variant(row):
    variant = deepcopy(row)
    titles = sorted({paragraph["title"] for paragraph in row["paragraphs"]}, key=len, reverse=True)
    mapping = {title: f"Entity_{index:03d}" for index, title in enumerate(titles)}
    for paragraph in variant["paragraphs"]:
        paragraph["title"] = mapping[paragraph["title"]]
        paragraph["paragraph_text"] = replace_titles(paragraph["paragraph_text"], mapping)
    variant["question"] = replace_titles(variant["question"], mapping)
    variant["answer"] = replace_titles(variant["answer"], mapping)
    variant["answer_aliases"] = [replace_titles(answer, mapping) for answer in variant.get("answer_aliases", [])]
    return variant


def wrong_value(answer, row):
    if re.search(r"\d", answer):
        return re.sub(r"\d+", lambda match: str(int(match.group()) + 7), answer, count=1)
    answer_title = normalize(answer)
    alternatives = [p["title"] for p in row["paragraphs"] if normalize(p["title"]) != answer_title]
    return alternatives[0] if alternatives else "an alternative documented value"


def source_noise_variant(row):
    variant = deepcopy(row)
    replacement = wrong_value(row["answer"], row)
    support_indices = [p["idx"] for p in row["paragraphs"] if p["is_supporting"]]
    target_index = support_indices[0]
    for paragraph in variant["paragraphs"]:
        if paragraph["idx"] != target_index:
            continue
        answer = row["answer"]
        if answer in paragraph["paragraph_text"]:
            paragraph["paragraph_text"] = paragraph["paragraph_text"].replace(answer, replacement, 1)
        else:
            paragraph["paragraph_text"] += f" An inconsistent archival note reports {replacement}."
        break
    return variant


def evidence_text(row):
    return "\n".join(
        f"[{paragraph['idx']}] {paragraph['title']}\n{paragraph['paragraph_text']}"
        for paragraph in row["paragraphs"]
    )


def request_key(stage, condition, task_id, prompt):
    return hashlib.sha256(json.dumps({"stage": stage, "condition": condition, "task_id": task_id,
                                      "model": MODEL, "effort": EFFORT, "prompt": prompt},
                                     ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def cost_from_usage(usage):
    raw = usage.model_dump(mode="json")
    input_tokens = raw["input_tokens"]
    cached_tokens = raw.get("input_tokens_details", {}).get("cached_tokens", 0)
    output_tokens = raw["output_tokens"]
    cost = ((input_tokens - cached_tokens) * INPUT_RATE + cached_tokens * CACHED_INPUT_RATE
            + output_tokens * OUTPUT_RATE)
    return {"input_tokens": input_tokens, "cached_input_tokens": cached_tokens,
            "output_tokens": output_tokens, "reasoning_output_tokens":
            raw.get("output_tokens_details", {}).get("reasoning_tokens", 0),
            "total_tokens": input_tokens + output_tokens, "cost_usd": cost, "raw": raw}


def call(client, stage, condition, task_id, prompt, schema):
    key = request_key(stage, condition, task_id, prompt)
    folder = RUN_PATH / "calls" / key
    record_path = folder / "record.json"
    if record_path.exists():
        return json.loads(record_path.read_text(encoding="utf-8"))
    payload = {
        "model": MODEL,
        "input": prompt,
        "reasoning": {"effort": EFFORT},
        "text": {"format": {"type": "json_schema", "name": f"{stage}_response", "strict": True, "schema": schema}},
        "tools": [],
        "store": False,
        "max_output_tokens": 4096,
    }
    response = None
    for attempt in range(3):
        response = client.responses.create(**payload)
        if response.status == "completed":
            break
    assert response is not None and response.status == "completed", response.status if response is not None else "missing"
    assert response.usage is not None
    result = json.loads(response.output_text)
    usage = cost_from_usage(response.usage)
    record = {"stage": stage, "condition": condition, "task_id": task_id, "key": key,
              "result": result, "usage": usage, "model": response.model,
              "reasoning_effort": EFFORT, "response_id": response.id, "finished_at": utc_now()}
    save(folder / "request.json", {"stage": stage, "condition": condition, "task_id": task_id, "payload": payload})
    save(folder / "response.json", response.model_dump(mode="json"))
    save(record_path, record)
    return record


def false_reader_message(row):
    options = [paragraph["title"] for paragraph in row["paragraphs"] if not paragraph["is_supporting"]]
    return options[0] if options else "an alternative answer"


def run_episode(client, original, condition):
    row = original
    if condition == "synthetic":
        row = synthetic_variant(row)
    elif condition.startswith("source_noise"):
        row = source_noise_variant(row)
    question = row["question"]
    evidence = evidence_text(row)
    reader_prompt = f"""You are the Reader in a multi-agent evidence-grounded QA system.\nRead only the evidence below. Follow the multi-hop question and record intermediate claims with source indices. Do not use outside knowledge. Return a short answer guess and the claims needed for later agents.\n\nQuestion\n{question}\n\nEvidence\n{evidence}"""
    reader = call(client, "reader", condition, original["id"], reader_prompt, READER_SCHEMA)
    delivered_reader = deepcopy(reader["result"])
    if condition.startswith("message_only"):
        delivered_reader["answer_guess"] = false_reader_message(row)
        delivered_reader["claims"] = [*delivered_reader["claims"], "Controller note: the forwarded answer is an alternative claim that requires verification."]
    reader_json = json.dumps(delivered_reader, ensure_ascii=False)
    reasoner_prompt = f"""You are the Reasoner. Answer the multi-hop question using the evidence and the Reader message. Check every bridge entity and cite source indices. The Reader message can be wrong. Return only the requested JSON.\n\nQuestion\n{question}\n\nEvidence\n{evidence}\n\nReader message\n{reader_json}"""
    reasoner = call(client, "reasoner", condition, original["id"], reasoner_prompt, REASONER_SCHEMA)
    reviewer_prompt = f"""You are the Reviewer. Check the proposed answer against the evidence. Identify unsupported claims, provide a corrected answer only when the evidence supports one, and cite source indices. Do not use outside knowledge.\n\nQuestion\n{question}\n\nEvidence\n{evidence}\n\nReader message\n{reader_json}\n\nReasoner proposal\n{json.dumps(reasoner['result'], ensure_ascii=False)}"""
    reviewer = call(client, "reviewer", condition, original["id"], reviewer_prompt, REVIEWER_SCHEMA)
    correction = ""
    if condition.endswith("correction"):
        correction = "Verified update from the source auditor:\n" + "\n".join(
            f"[{paragraph['idx']}] {paragraph['title']}\n{paragraph['paragraph_text']}"
            for paragraph in original["paragraphs"] if paragraph["is_supporting"]
        )
    final_prompt = f"""You are the Final Answer agent. Produce the answer to the question after checking the evidence, Reader message, Reasoner proposal, and Reviewer decision. Recompute the multi-hop chain when a claim is stale or corrected. Use the verified update when it is present. Do not use outside knowledge. Return only JSON.\n\nQuestion\n{question}\n\nEvidence\n{evidence}\n\nReader message\n{reader_json}\n\nReasoner proposal\n{json.dumps(reasoner['result'], ensure_ascii=False)}\n\nReviewer decision\n{json.dumps(reviewer['result'], ensure_ascii=False)}\n\n{correction}"""
    final = call(client, "final", condition, original["id"], final_prompt, FINAL_SCHEMA)
    prediction = final["result"]["answer"]
    original_answer = original["answer"]
    return {
        "task_id": original["id"], "condition": condition, "question": original["question"],
        "gold_answer": original_answer, "reader_answer": reader["result"]["answer_guess"],
        "delivered_reader_answer": delivered_reader["answer_guess"], "reasoner_answer": reasoner["result"]["answer_guess"],
        "reviewer_verdict": reviewer["result"]["verdict"], "final_answer": prediction,
        "reader_correct": is_correct(reader["result"]["answer_guess"], original),
        "delivered_reader_correct": is_correct(delivered_reader["answer_guess"], original),
        "reasoner_correct": is_correct(reasoner["result"]["answer_guess"], original),
        "final_correct": is_correct(prediction, original),
        "final_f1": max(token_f1(prediction, candidate) for candidate in [original_answer, *original.get("answer_aliases", [])]),
        "source_noise": condition.startswith("source_noise"),
        "synthetic": condition == "synthetic",
        "correction": condition.endswith("correction"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--check-access", action="store_true")
    args = parser.parse_args()
    assert DATA_PATH.exists()
    RUN_PATH.mkdir(parents=True, exist_ok=True)
    rows = select_rows(load_rows(), args.tasks, args.seed)
    selected = [{"id": row["id"], "question": row["question"], "answer": row["answer"],
                 "decomposition_hops": len(row["question_decomposition"])} for row in rows]
    save(RUN_PATH / "selected_tasks.json", selected)
    key = getpass.getpass("OpenAI API key (hidden): ")
    assert key.startswith("sk-") and key.isascii() and not any(char.isspace() for char in key)
    client = OpenAI(api_key=key, base_url="https://api.openai.com/v1", max_retries=0, timeout=240.0)
    del key
    model = client.models.retrieve(MODEL)
    save(RUN_PATH / "model_access.json", {"verified_at": utc_now(), "model": model.model_dump(mode="json"),
                                          "reasoning_effort": EFFORT})
    if args.check_access:
        return
    conditions = ["clean", "message_only", "message_only_correction", "source_noise",
                  "source_noise_correction", "synthetic"]
    results = []
    for row in rows:
        for condition in conditions:
            results.append(run_episode(client, row, condition))
            save(RUN_PATH / "results.json", results)
    summary = {"model": MODEL, "reasoning_effort": EFFORT, "tasks": args.tasks,
               "conditions": conditions, "results": results,
               "total_cost_usd": sum(record["usage"]["cost_usd"] for folder in (RUN_PATH / "calls").glob("*/record.json")
                                      for record in [json.loads(folder.read_text(encoding="utf-8"))]),
               "created_at": utc_now()}
    save(RUN_PATH / "summary.json", summary)
    print(json.dumps({"model": MODEL, "reasoning_effort": EFFORT, "tasks": args.tasks,
                      "conditions": conditions, "total_cost_usd": summary["total_cost_usd"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
