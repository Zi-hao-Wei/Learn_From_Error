# Learning from Error Cascades

This package contains the current paper source, the MuSiQue experiment code, the public data subset used in the experiment, and the result files needed for continued analysis.

## Contents

- `paper/main.tex` is the current paper source. It keeps the earlier 2WikiMultihopQA, HotpotQA, and Claude Haiku results and adds the MuSiQue stress evaluation.
- `paper/references.bib` contains the cited references.
- `paper/icml2026.sty` is included for later template conversion. The current `main.tex` still uses the existing report style.
- `experiment/run_demo.py` contains shared model calls, data transformations, scoring, and response caching.
- `experiment/run_100_rules.py` defines the 32-configuration search protocol and the eight-configuration main ablation.
- `experiment/build_current_ablation.py` rebuilds the 2,400 current-version ablation episodes.
- `experiment/build_random_selected.py` evaluates the two additional configurations selected by the random-search repetitions.
- `data/musique_ans_v1.0_dev.jsonl` is the public MuSiQue-Ans development file used to create the frozen split.
- `results/` contains the frozen split, development summary, search selections, and current-version test results.

## Current findings

The MuSiQue test contains 100 questions and three conditions. Each of the eight ablation configurations has 100 episodes in each condition.

| Configuration | Clean | Source-noise | Synthetic | Mean |
|---|---:|---:|---:|---:|
| Baseline `00000` | 25.0% | 17.0% | 16.0% | 19.3% |
| Consistency check `00001` | 22.0% | 19.0% | 24.0% | 21.7% |
| Context refresh `00010` | 18.0% | 15.0% | 23.0% | 18.7% |
| Source verification `10000` | 19.0% | 14.0% | 21.0% | 18.0% |
| Correction broadcast `01000` | 17.0% | 15.0% | 21.0% | 17.7% |
| Dependent revision `00100` | 15.0% | 13.0% | 16.0% | 14.7% |
| `11100` | 14.0% | 12.0% | 15.0% | 13.7% |
| `11111` | 17.0% | 9.0% | 15.0% | 13.7% |

Score-only and trace-guided search both select `10000` on the development split. Its held-out mean is 18.0%. The five random-search selections have held-out means of 13.7%, 21.7%, 14.7%, 21.7%, and 18.0%, with an average of 18.0%. The current evidence points to development-test mismatch. Source verification lowers reader-to-final regression and the false-retraction proxy, yet it does not maximize final answer accuracy. The consistency check is the strongest single rule in this configuration space.

## Environment

Use Python 3.12 or a compatible recent Python version. Install the API client with:

```bash
python -m pip install openai==3.37.0
```

The scripts use the OpenAI Responses API and require access to `gpt-5.6-luna`. The API key is read through a hidden terminal prompt. Do not place credentials in source files, shell history, result files, or commits.

## Reproducing the MuSiQue experiment

Run all commands from this directory. The script creates a local `run_100_rules` directory next to the experiment scripts. Existing completed response records are reused by request hash.

```bash
python experiment/run_100_rules.py --tasks 100 --dev-tasks 20 --validation-tasks 20 --workers 1
```

The script freezes 20 development questions, 20 validation questions, and 100 test questions. It evaluates the development search, the eight main configurations, selected configurations, and the validation split. A single worker is recommended when sharing one result directory.

To rebuild the clean current-version main ablation independently of older cached prompt variants:

```bash
python experiment/build_current_ablation.py
```

To evaluate the two extra random-search configurations:

```bash
python experiment/build_random_selected.py
```

Both scripts request the API key through hidden input and save their results in `run_100_rules`. They do not contain a key or a user-specific path.

## Extending the experiment

The five configuration bits follow this order:

1. source verification
2. correction broadcast
3. dependent-claim revision
4. context refresh
5. consistency check

Add a new condition in `condition_row`, add its name to `CONDITIONS`, and describe its data transformation before running it. Keep the question IDs and all variants in one frozen split. Store a new run in a new directory when changing prompts or transformations. Do not merge result files produced by different prompt versions.

For new search methods, keep the 32-configuration candidate space and the development budget fixed. Record the selected configuration before evaluating the held-out test. Compare selection methods with the same candidate count and the same development questions.

HotpotQA is retained as an auxiliary benchmark. Terminal-agent benchmarks require a separate tool-use controller and evaluator, so they are outside this package's current QA protocol.

## Privacy and credentials

This package contains no API key, author names, email addresses, local absolute paths, private logs, or raw account metadata. The result files contain model outputs and task-level measurements needed for analysis. Create a private local copy if additional raw request records are required for debugging.

## Paper build

The current paper source uses the existing report style. The included `icml2026.sty` allows a group member to perform the later ICML template conversion. From `paper/`, compile `main.tex` with the selected LaTeX toolchain and the accompanying bibliography file.
