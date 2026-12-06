# v2 small-scale results (Codex backend)

Agents: gpt-5.6-luna (effort none); optimizer: gpt-6.2-astra (effort high).
Dev: 30 questions x 3 conditions; test: 100 questions x 3 conditions.

| Candidate | Selected by | Dev acc | Test clean | Test source-noise | Test synthetic | Test mean | Δ vs baseline [95% CI] | W/L | sign p |
|---|---|---:|---:|---:|---:|---:|---|---|---:|
| `10101+f882627f` | llm_trace_rewrite | 51.1% | 36.0% | 29.0% | 39.0% | 34.7% | +14.3 [+8.3, +20.7] | 58/15 | 0.000 |
| `10000` | greedy_single_rule | 32.2% | 23.0% | 19.0% | 21.0% | 21.0% | +0.7 [-4.0, +5.3] | 25/23 | 0.885 |
| `00000` | random, llm_score_only | 31.1% | 20.0% | 19.0% | 22.0% | 20.3% | — | — | — |
| `00001` | (reference) | 31.1% | 21.0% | 15.0% | 24.0% | 20.0% | -0.3 [-4.3, +3.3] | 21/22 | 1.000 |

## Selected candidates

- **greedy_single_rule** → `10000`  
  10000: built-in rules = source verification
- **random** → `00000`  
  00000: built-in rules = none
- **llm_score_only** → `00000`  
  00000: built-in rules = none
- **llm_trace_rewrite** → `10101+f882627f`  
  10101+f882627f: built-in rules = source verification, dependent-claim revision, consistency check  
      custom rule for reader: Trace forward from the starting clue and backward from passages expressing the requested relation. Match identifiers and qualifiers where the paths meet. Pass the best answer, its endpoint citation, and the weakest bridge separately so later agents can revisit that bridge without losing the candidate.  
      custom rule for reviewer: Review the proposed answer value separately from its explanation. Accept equivalent wording. If a link fails, identify it and say whether it is missing or contradicted. Propose a replacement only if you can name it and cite evidence that favors it over the incumbent.  
      custom rule for final: Select one concrete value even if every chain is incomplete. Compare the reader’s value with alternatives from later agents or passages by endpoint subject, requested relation, and bridge fit. A verdict or insufficiency statement is not an alternative. Return only the winning value with the requested qualifiers.
