# AIgnition — Probabilistic Revenue & ROAS Forecaster

A forecasting utility for digital-marketing agencies. It ingests channel-level ad
data (Google, Meta, Microsoft/Bing), produces **probabilistic** 30/60/90-day forecasts
of revenue and ROAS at channel / campaign-type / campaign level, supports budget
simulation, and generates AI-assisted causal summaries.

Built for the NetElixir AIgnition 3.0 hackathon.

## Methodology in one line

A per-horizon **median ensemble of statistical time-series models** (Holt-Winters/ETS,
deseasonalized ARIMA, and a Theta + damped-ETS blend), selected by a walk-forward
bake-off, with globally-calibrated P10/P50/P90 intervals. See `docs/TECHNICAL.md`.

## Quick start

```bash
pip install -r requirements.txt
./run.sh                              # uses ./data, ./pickle/model.pkl, ./output/predictions.csv
# or explicitly:
./run.sh ./data ./pickle/model.pkl ./output/predictions.csv
```

`run.sh` runs the full pipeline end-to-end — **feature generation → load pickled model
→ write probabilistic predictions** — fully offline, deterministic (seeded), with no
network calls, exactly as the submission guide requires.

### Retrain (optional)

The trained `pickle/model.pkl` is committed, so retraining is not required:

```bash
python src/train.py --data-dir ./data --out ./pickle/model.pkl
```

### AI causal summary (optional, separate from scoring)

The scored `run.sh` pipeline is fully offline and needs **no API key**. The AI causal
summary is a separate command. To enable the LLM narration, provide an OpenAI key in
either of two ways, then run with `--use-llm`:

```bash
# option 1 — environment variable
export OPENAI_API_KEY=sk-...                 # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
python src/insights.py --use-llm

# option 2 — .env file (auto-loaded)
echo "OPENAI_API_KEY=sk-..." > .env
python src/insights.py --use-llm
```

Model defaults to `gpt-4o-mini` (override with `OPENAI_MODEL`). **Without a key it
automatically produces a grounded rule-based summary** — so it never errors. The LLM
only narrates figures the engine computed (revenue/ROAS ranges, channel materiality,
marginal-ROAS economics) and is prompted to prioritize by revenue share and explain
*why* the outlook moves — it never invents numbers.

## Repository layout

```
aignition-forecaster/
├── run.sh                  # single entry point (DATA_DIR MODEL_PATH OUTPUT_PATH)
├── requirements.txt        # pinned: pandas, numpy, statsmodels, scipy
├── data/                   # sample CSVs; overwritten with held-out data at test time
├── pickle/model.pkl        # committed model artifact (light metadata + calibration)
├── src/
│   ├── ingest.py           # dynamic file detection + normalization + validation
│   ├── forecast_stat.py    # per-horizon ensemble forecaster (ETS / ARIMA / Theta)
│   ├── forecast.py         # earlier heuristic (used by the insights layer)
│   ├── budget_response.py  # spend→revenue saturation curves + simulation
│   ├── train.py            # fit segments → pickle
│   ├── generate_features.py# step 1 of run.sh
│   ├── predict.py          # step 2 of run.sh → predictions.csv
│   └── insights.py         # AI-assisted causal summaries
└── docs/
    ├── TECHNICAL.md        # methodology, model selection, assumptions, limitations
    ├── ARCHITECTURE.md     # stack + pipeline + LLM workflow
    └── DEMO.md             # demo walkthrough
```

## Input data

The pipeline reads every `*.csv` in `data/` and detects the channel from its column
signature (not the filename), so renamed test files still route correctly. It expects
the three documented schemas (Google Ads, Meta Ads, Microsoft/Bing Ads). Row count is
not assumed.

## Output

`output/predictions.csv` — tidy long format, one row per (segment × horizon × metric ×
quantile band):

| column | meaning |
|---|---|
| `level` | total / channel / campaign_type / campaign |
| `channel`, `campaign_type`, `campaign` | segment identifiers (`ALL` where rolled up) |
| `horizon_days` | 30 / 60 / 90 |
| `metric` | `revenue` or `roas` |
| `p10`, `p50`, `p90` | 80% central probabilistic interval |
| `regime` | `stable` or `q4_transition` |
| `confidence` | high / medium / low |

## Environment

- Python 3.10
- pandas, numpy, statsmodels, scipy (pinned in `requirements.txt`)
- No GPU, no internet at run time.
