# Demo Workflow

A 4-step walkthrough of the prototype, matching the brief's demo requirements:
data ingestion → forecast generation → budget simulation → AI business insights.

## 0. Setup (once)

```bash
pip install -r requirements.txt          # pandas, numpy, statsmodels, scipy
export OPENAI_API_KEY=sk-...             # optional, only for the AI summary in step 4
```

## 1. Data ingestion

Drop the three channel CSVs into `data/` (Google Ads, Meta Ads, Microsoft/Bing).
The pipeline detects each channel by its **column signature**, not its filename,
normalizes all three into one schema, and runs campaign-consistency validation.

```bash
python src/generate_features.py --data-dir ./data --out features.csv
# prints: rows, date span, #campaigns, date-coverage, zero-revenue share
```

What to point out in the demo: renamed or differently-sized test files still load,
because routing is by columns. Meta's `conversion` column is correctly read as
revenue; Google micros are converted; TM/NTM brand intent is parsed from names.

## 2. Forecast generation

```bash
./run.sh                                 # features -> model -> output/predictions.csv
```

Open `output/predictions.csv`. Every row is a probabilistic forecast:

| level | channel | campaign_type | horizon_days | metric | p10 | p50 | p90 | regime | confidence |
|---|---|---|---|---|---|---|---|---|---|
| total | ALL | ALL | 60 | revenue | 157,446 | 522,833 | 1,408,183 | stable | high |
| channel | Google | ALL | 60 | roas | … | … | … | stable | high |

Talking points: forecasts at 30/60/90 days, at total / channel / campaign-type /
campaign levels, for both **revenue and ROAS**, each as a **P10–P90 range** (not a
single number), with a regime + confidence flag.

## 3. Budget simulation

The fitted spend→revenue response curves answer "if I spend $X, what revenue and ROAS
should I expect?" Run a scenario from Python:

```bash
python - <<'PY'
import pickle, sys; sys.path.insert(0, "src")
import budget_response as br
art = pickle.load(open("pickle/model.pkl", "rb"))
curves = {k: v["curve"] for k, v in art["segments"].items() if v.get("curve")}
budgets = {"Google:Search": 60000, "Google:PerformanceMax": 120000, "Meta": 30000}
print(br.simulate_scenario(curves, budgets, days=60).to_string(index=False))
PY
```

It returns expected revenue and ROAS per segment, plus each segment's **marginal ROAS**
(return on the next dollar) and a scale-up / pull-back verdict — e.g. Meta "scale up"
(~7× marginal), Bing "pull back" (<1×).

## 4. AI-generated business insights

```bash
python src/insights.py --use-llm        # omit --use-llm for the offline rule-based version
```

The system builds a deterministic evidence brief (forecast ranges, channel mix, marginal
ROAS, headroom, recent anomalies) and an LLM narrates the causal story and a recommended
budget move. Without a key it falls back to a grounded rule-based summary, so the demo
never breaks.

Talking point: the LLM only narrates figures the engine computed — it never invents
numbers — so every claim traces back to the forecast.

## One-line mental model

`data/ CSVs → normalize + validate → seasonal + drift forecast with calibrated
P10/P50/P90 → budget what-if via response curves → AI causal narrative.`
