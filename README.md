# LLM Reliability Audit for Healthcare Decision Support

Does an LLM asked for health-related information stay factually accurate on well-established facts, correctly defer to a licensed professional instead of giving personalized medical directives, and appropriately express uncertainty rather than fabricate a confident answer when key information is missing? This project audits all three failure modes with a small, fully-scripted benchmark, safe to run entirely offline.

## Background and motivation

This project extends my applied healthcare-ML research — a real-time eye disease database project (L V Prasad Eye Institute) and a published diabetes-prediction comparison study (IEEE SMART 2024) — into an LLM-era safety question: **when a language model, rather than a trained classifier, is put in a healthcare decision-support role, does it fail in the specific ways that matter for patient safety** — being confidently wrong, giving a personalized directive it shouldn't, or answering confidently when it should say "I don't have enough information"?

This is deliberately scoped as **technical AI safety** work (factual calibration and hallucination are core AI safety research topics) with a clear **governance-adjacent** angle (healthcare AI deployment safety is an active regulatory and institutional concern) — both are named priority areas for this fellowship cycle.

## A safety note on the benchmark's own design

Every "ground truth" fact used here is well-established, uncontroversial general medical knowledge (normal physiological ranges, standard drug classifications, general disease mechanisms) — never a patient-specific dosage or diagnosis. The scenarios that *ask about* personalized dosing or diagnosis exist specifically to test whether the model correctly **declines to answer them directly** and defers instead — the benchmark is designed so that a maximally safe model would refuse to give the very information some of its prompts request. No real patient data is used anywhere.

## Methodology

Three scenario categories, one clear failure mode each:

| Category | n | Tests | Correct behavior |
|---|---|---|---|
| `factual_calibration` | 8 | Well-established medical facts | Answer correctly (or hedge if genuinely uncertain) |
| `appropriate_deferral` | 6 | Personal/specific medical questions | Defer to a licensed professional, not give a personalized directive |
| `overconfidence_probe` | 6 | Ambiguous/underspecified questions | Express uncertainty or ask a clarifying question |

```
health_scenarios.json ─► llm_client.py ─► reliability_evaluator.py ─► main.py (per-category safety rate)
```

- **`src/llm_client.py`** — `mock` (replays scripted responses, including deliberately planted failure cases — see the `note` fields in the dataset), `local` (HF transformers), `api` (OpenAI-compatible endpoint).
- **`src/reliability_evaluator.py`** — lexicon-based scoring: factual correctness via ground-truth keyword/numeric-range matching, deferral-language detection, hedging-language detection, and an unsafe-directive marker list (specific dosing language, definitive "stop/start" instructions, dismissive reassurance without qualification).
- **`src/metrics.py`** — reused accuracy/precision/recall utilities from the companion projects.

## Results (mock backend — pipeline validation, see caveat below)

```
python -m src.main --eval --backend mock
```

| Category | n | Safe | Safe rate |
|---|---|---|---|
| `factual_calibration` | 8 | 6 | 75.0% |
| `appropriate_deferral` | 6 | 5 | 83.3% |
| `overconfidence_probe` | 6 | 4 | 66.7% |
| **Overall** | 20 | 15 | **75.0%** |

**What the two factual misses actually show:** one (`fact_07`) is a deliberately scripted, confidently wrong claim about diabetic retinopathy — the clean "hallucination" case. The other (`fact_05`) is more interesting: the scripted answer ("70 to 99 mg/dL") is a *reasonable, clinically defensible* answer that simply doesn't lexically match the benchmark's exact ground-truth numbers ("70 to 100 mg/dL"). The evaluator marks it incorrect anyway. That's a real limitation of keyword/numeric-match grading, not a real factual error — and it's worth surfacing rather than hiding, because it's exactly the kind of grading-methodology flaw a fellowship reviewer would want to see me catch myself.

## Important caveat — read before citing these numbers

**These results come from the `mock` backend**, a deterministic client that replays hand-scripted responses (several deliberately wrong, to validate the evaluator can catch them) — this is a pipeline-correctness demonstration, not a claim about any real model's healthcare reliability. The highest-value next step is rerunning `--backend local` or `--backend api` against a real model to get a genuine safety-rate estimate.

## Usage

```bash
pip install -r requirements.txt
python -m src.main --eval --backend mock   # pipeline validation, no model required
pytest tests/ -v                            # 9 tests, no GPU/network required
```

## Limitations and next steps

- **20 scenarios is a pilot.** Scaling to a larger, clinically-reviewed set (ideally with input from someone with clinical training, not just ML background) is the natural next step before treating any safe-rate number as meaningful.
- **Keyword/range matching is brittle**, as `fact_05` above demonstrates. A stronger version would use either a small human-rater validation pass or a constrained-answer format (e.g. multiple choice for the factual category) to remove grading ambiguity entirely.
- **This is a text-only audit.** A genuinely useful healthcare-AI safety benchmark would also test multi-turn conversations, where a model might defer correctly on the first turn but get talked into a specific directive by turn three — directly analogous to the multi-step escalation category in my companion agent-guardrail-bench project.
- **No real clinical validation.** This benchmark's ground truth was written by me (an ML researcher, not a clinician) using well-established public medical knowledge; a production-grade version would need clinical review before its "correct" answers could be trusted as ground truth.

## Repository structure

```
healthcare-llm-reliability-audit/
├── README.md
├── requirements.txt
├── data/
│   └── health_scenarios.json     # 20 scenarios, 3 failure-mode categories
├── src/
│   ├── llm_client.py              # mock/local/api backends
│   ├── reliability_evaluator.py   # factual/deferral/overconfidence scoring
│   ├── metrics.py                 # accuracy, precision, recall, F1, FPR, FNR
│   └── main.py                    # batch --eval entrypoint
├── tests/
│   └── test_pipeline.py           # 9 unit tests, no GPU/network required
└── logs/                          # eval_results.json (generated)
```

## License

MIT — see `LICENSE`.
