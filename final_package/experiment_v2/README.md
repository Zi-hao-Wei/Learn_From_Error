# experiment_v2: Trace-guided Rule Synthesis (MuSiQue, Codex backend)

Method, experiment design, and results: [`v2_method_and_experiment.md`](v2_method_and_experiment.md).
Result table: [`run_v2/report.md`](run_v2/report.md); full numbers: `run_v2/summary.json`.

## Files

- `run_v2.py` — splits, episode runner (identical prompts to `experiment/run_100_rules.py` when no custom rules), four selection methods with equal dev budget, test evaluation, paired statistics, report.
- `codex_backend.py` — runs model calls through the local Codex CLI (ChatGPT login) with an isolated `CODEX_HOME`, a neutral base instruction (`base_instructions.txt`), strict JSON output, and request-hash caching.
- `check_prompts.py` — offline check that v2 prompts equal v1 prompts for plain bit configurations.
- `probe_tokens.py` — runs one real episode and prints per-call token usage.
- `start_v2.bat` — launches the full run (resumable).
- `run_v2/` — selections (frozen before test), candidate registry, per-episode results for development and test, progress log. Raw call records (`run_v2/calls/`) are not committed.

## Run

```bat
conda activate error-cascades
mkdir "%USERPROFILE%\.codex_exp" & copy "%USERPROFILE%\.codex\auth.json" "%USERPROFILE%\.codex_exp\"
python experiment_v2\run_v2.py --workers 6 --budget 6
```

Agents: `gpt-5.6-luna` (effort none). Optimizer: `gpt-6.2-astra` (effort high). Requires an authenticated Codex CLI;
set `CODEX_EXE` if it is not found under `%LOCALAPPDATA%\OpenAI\Codex\bin`.

## Out-of-distribution check: HotpotQA

- `ood_hotpotqa.py` — applies the frozen rules (`10101+f882627f`) unchanged to 100 HotpotQA distractor-validation questions (yes/no answers removed, sorted by `sha256("20261208:"+id)`), under the same three conditions, against Baseline `00000` and best single rule `10000`.
- `start_ood.bat` — launcher; expects the HotpotQA parquet at `..\ood_data\hotpot_distractor_validation.parquet` (from `hotpotqa/hotpot_qa` on Hugging Face).
- `run_ood_hotpotqa/` — selected questions (`hotpotqa_ood100.jsonl`), per-episode results, `report_ood.md`, `summary_ood.json`. Raw call records are not committed.

Result (300 runs each): Baseline 48.7%, best single rule 44.0% (−4.7, p = 0.013), written rules 50.0% (+1.3, n.s.); final refusals 21 → 6. See section 5.4 of `v2_method_and_experiment.md`.
