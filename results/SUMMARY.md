# H₀ evaluation results

Engine 0.1.0, verdict rules 1.0.0. Reproduce with `make eval`.

## Hypothesis benchmark

90 claims: 20 planted (true), 50 false, 20 documented anomalies on NIFTY 50 (truth unknown).

| Metric | H₀ (with FDR ledger) | H₀ without FDR |
|---|---|---|
| True acceptance rate (planted effects) | 100.0% | 100.0% |
| False acceptance rate (false claims) | 0.0% | 0.0% |
| Documented anomalies replicated on NIFTY 50 | 0.0% | 0.0% |
| Inconclusive (all claims) | 5.6% | — |

Calibration: among the 40 claims where there is truly nothing to find (placebo signals, pure noise), 5.0% have a raw p-value below 0.05; a calibrated test gives about 5%.

## Bug corpus

63 strategies: 10 clean, 53 with exactly one injected bug; 63 executed in the sandbox.

| Detector | Bugs found (recall) | Clean files flagged |
|---|---|---|
| Static rules | 88.7% | 0.0% |
| Canary tests | 50.9% | 0.0% |
| Hybrid (static + canary) | 100.0% | 0.0% |
| LLM-only review (63 of 63 files answered) | 100.0% | 80.0% |

## Event-study checks

200 simulated stocks per row, 20 events each, BMP test at 5%.

| Planted abnormal return | Detected |
|---|---|
| none | 6.0% (false-positive rate) |
| 1% | 55.0% |
| 2% | 98.0% |

## LLM baselines

Answered by: `gemini/gemini-3.5-flash-lite` (281 calls). Items the model did not answer (for example when a free-tier quota ran out) are left out of the rates; the counts are shown.

| Metric | Value | Answered |
|---|---|---|
| LLM-only judge: planted claims called supported | 100.0% | 20 of 20 |
| LLM-only judge: false claims called supported | 10.0% | 50 of 50 |
| LLM-only judge: documented anomalies called supported | 95.0% | 20 of 20 |
| Formalisation accuracy (signal and direction) | 98.9% | 90 of 90 |

Generated in 602 s.
