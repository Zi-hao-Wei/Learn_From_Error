import getpass
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN_PATH = ROOT / "run_100_rules"
sys.path.insert(0, str(ROOT))
import run_100_rules as experiment
import run_demo as demo

experiment.RUN_PATH = RUN_PATH
demo.RUN_PATH = RUN_PATH
rows_by_id = {row["id"]: row for row in demo.load_rows()}
split_rows = json.loads((RUN_PATH / "frozen_splits.json").read_text(encoding="utf-8"))["test"]
configs = ["00101", "00110"]
key = getpass.getpass("OpenAI API key (hidden): ")
from openai import OpenAI
client = OpenAI(api_key=key, base_url="https://api.openai.com/v1", max_retries=0, timeout=600.0)
del key

results = []
jobs = [(rows_by_id[item["id"]], config, condition)
        for config in configs
        for condition in experiment.CONDITIONS
        for item in split_rows]
for index, (row, config, condition) in enumerate(jobs, start=1):
    results.append(experiment.run_episode(client, row, config, condition))
    if index % 25 == 0:
        demo.save(RUN_PATH / "current_random_selected_results.json", results)
        print(f"completed={index}", flush=True)
demo.save(RUN_PATH / "current_random_selected_results.json", results)
print(f"completed={len(results)}", flush=True)
