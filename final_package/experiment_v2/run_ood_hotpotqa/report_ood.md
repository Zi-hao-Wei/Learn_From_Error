# OOD check: frozen rules on 100 HotpotQA questions

Rules were frozen on MuSiQue and applied without any change. 100 questions × 3 conditions = 300 runs each.

| Rules | Clean | Source-noise | Anonymized | Mean | Δ vs Baseline [95% CI] | W/L | sign p | Final refusals* |
|---|---:|---:|---:|---:|---|---|---:|---:|
| Baseline `00000` | 56.0% | 42.0% | 48.0% | 48.7% | — | — | — | 21 |
| Best single rule `10000` | 51.0% | 38.0% | 43.0% | 44.0% | -4.7 [-8.7, -1.0] | 7/21 | 0.013 | 22 |
| Written rules `10101+f882627f` | 61.0% | 43.0% | 46.0% | 50.0% | +1.3 [-2.0, +5.0] | 15/11 | 0.557 | 6 |

*Refusals: final answers such as “cannot be determined” / “insufficient evidence” (regex count).
