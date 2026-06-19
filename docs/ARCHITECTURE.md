# Architecture Overview

## Stack

| Layer | Choice | Rationale |
|---|---|---|
| Language | Python 3.10 | ubiquitous, matches scoring environment |
| Compute | pandas, numpy, statsmodels, scipy (pinned) | statsmodels powers the ETS/ARIMA ensemble members; the pickle stores only light metadata + calibration, so there is no heavy trained object to version-mismatch |
| Model artifact | pure-Python pickle (`pickle/model.pkl`) | self-contained, offline, version-safe |
| Entry point | `run.sh` (bash, `set -euo pipefail`) | single command, fails loudly |
| AI layer | Anthropic / OpenAI / Gemini SDK (optional) | narration only, isolated from scoring |
| Frontend (demo) | CSV + Markdown outputs; optional notebook/Streamlit view | keeps the scored path headless; visuals are a thin layer over `predictions.csv` |

## Forecasting pipeline (the scored path)

```
            ┌──────────────┐     ┌───────────────────┐     ┌──────────────────┐
 data/*.csv │ generate_    │     │  predict.py       │     │ output/          │
 ──────────▶│ features.py  │────▶│  • load model.pkl │────▶│ predictions.csv  │
            │ • detect ch. │ csv │  • level0 from data│     │ (P10/P50/P90,    │
            │ • normalize  │     │  • seasonal point  │     │  revenue & ROAS, │
            │ • validate   │     │  • conformal bands │     │  4 levels)       │
            └──────────────┘     │  • rollup→campaign │     └──────────────────┘
                                 └───────────────────┘
        run.sh orchestrates both steps; offline, seeded, deterministic.
```

### Training (offline, one-time, committed)
```
data/*.csv ─▶ train.py ─▶ per-segment { seasonal shape, conformal calibration,
                                         budget-response curve } ─▶ pickle/model.pkl
```
The pickle stores only learned, transferable structure (seasonal shapes,
calibration tables, response curves). The current business *level* is intentionally
not baked in — it is recomputed from the held-out data at predict time.

## LLM integration workflow (the demo path, not scored)

```
predictions.csv ┐
features.csv    ├─▶ insights.build_evidence() ─▶ structured evidence brief (JSON)
model.pkl       ┘                                   │
                                                     ├─ rule_based_summary()  (always works, offline)
                                                     └─ llm_summary()         (optional; LLM narrates the brief)
                                                                 │
                                                                 ▼
                                                    output/insights.md  +  *_evidence.json
```

Key property: the LLM receives only computed facts and is instructed to narrate,
not invent. Every sentence in the summary traces back to a number in the evidence
brief, preserving the calibrated-forecast guarantee.

## Design principles

1. **Offline & deterministic scored path** — no network, seeded RNG, relative paths only.
2. **Version-safe artifact** — pure numpy/pandas; nothing that can fail to unpickle.
3. **Dynamic data reading** — channel detected from columns; row count not assumed.
4. **Honest uncertainty** — calibrated, regime-aware intervals; confidence labels.
5. **Separation of concerns** — forecasting (scored) vs narration (interactive) are decoupled.
