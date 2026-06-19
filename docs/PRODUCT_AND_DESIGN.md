# Product & Design

How the AIgnition forecaster is built as a *product* for marketers — its features, the
UX/design decisions behind the dashboard, and how each maps to the brief's
**Practical Relevance** and **Product Thinking** evaluation criteria.

## 1. Features

| Feature | What it does |
|---|---|
| Probabilistic forecasts | Revenue and ROAS over 30/60/90 days, as P10/P50/P90 ranges (not point guesses) |
| Multi-level views | Total → channel → campaign-type → campaign, all from one model |
| Per-horizon models | The ensemble auto-selects the best-validated model combination for each horizon |
| Budget simulator | Enter planned spend per segment → expected revenue & ROAS from fitted response curves |
| Scenario comparison | Side-by-side "current baseline vs your plan" with revenue/ROAS deltas |
| Campaign drill-down | Expand any channel into its campaign-type and top-campaign forecasts |
| Marginal-ROAS guidance | Return on the *next* dollar per segment, with scale-up / pull-back verdicts |
| AI causal insight | Plain-language "why" and a recommended budget move, narrated by OpenAI |
| Confidence & regime flags | Every forecast labels its confidence and whether it's in the volatile Q4 regime |
| Dynamic, validated ingestion | Channel detected by columns; campaign-consistency validation surfaced |

## 2. Design decisions (the dashboard)

The dashboard is deliberately organized around **how a marketer actually works**, not
around the model internals.

- **A four-step workflow strip** (ingest → forecast → simulate → explain) makes the
  flow legible at a glance — directly serving *clarity of workflow*.
- **Forecasts shown as a range bar**, with P10/P50/P90 marked and the 80% band shaded,
  instead of a lone number. This communicates uncertainty honestly and visually —
  *communicating forecasts effectively*. The marketer reads P50 as the headline and the
  band width as "how much to trust it."
- **Confidence and Q4-regime chips** on every figure, so low-confidence/volatile cases
  are never mistaken for solid ones.
- **Horizon toggle (30/60/90)** keeps the planning window one click away.
- **Scenario comparison** (baseline vs plan, with % deltas) turns the forecast into a
  decision tool — *operational usefulness*: a marketer can weigh a reallocation before
  committing budget.
- **Campaign drill-down** lets the same view answer both "how's the business?" and
  "which campaign is driving it?" — *business interpretability* at every level.
- **Plain-language AI insight** translates the numbers into a recommendation, so a
  non-technical stakeholder gets the "so what."

### Visual language
- **NetElixir brand orange** (`#F47A20` → `#FF9A4D`) as the accent, so the tool looks
  tailored for the client/judges rather than generic.
- **Glassmorphism**: frosted, translucent cards with backdrop blur over a dark gradient
  canvas — a modern, focused look that keeps attention on the numbers.
- **Accessibility**: status is encoded as text *and* color (never color alone); a
  screen-reader summary precedes the visual; numbers are always rounded for legibility.

## 3. Mapping to the evaluation criteria

**Practical relevance**
- *Alignment with real e-commerce marketing workflows* — channel/type/campaign forecasts
  plus budget planning mirror how agencies actually allocate and report.
- *Operational usefulness* — the budget simulator and scenario comparison answer the core
  question "if I spend $X, what revenue and ROAS should I expect, and is it better than
  today?"
- *Business interpretability* — P50 headline + 80% band + drill-down + plain-language
  insight make every forecast explainable to a marketer or a CFO.

**Product thinking**
- *Clarity of workflow* — the four-step strip and a single linear scroll.
- *Simplicity and usability* — one primary number per card, minimal controls, sensible
  defaults (baseline pre-filled).
- *Ability to communicate forecasts effectively* — range bars, confidence/regime chips,
  and AI narration, all reinforcing that a forecast is a *range with a reason*.

## 4. Architecture of the demo

A thin React frontend (served via CDN, no build step) over the same Flask API that wraps
the forecasting modules. It is intentionally separate from the scored `run.sh` pipeline,
which stays offline and headless — the dashboard is the human-facing layer over the same
`predictions.csv`.

## 5. Methodology grounding (selected references)

The ensemble approach is grounded in established forecasting research: forecast
combination is one of the most robust ways to improve accuracy, and a simple average is
famously hard to beat.

- Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* — forecast combinations (otexts.com/fpp2/combinations.html).
- Clemen (1989), "Combining forecasts: A review and annotated bibliography," *International Journal of Forecasting*.
- Wang et al. (2023), "Forecast combinations: An over 50-year review," *International Journal of Forecasting*.
- Assimakopoulos & Nikolopoulos (2000), the Theta method — a top performer in the M3/M4 competitions.
- Hyndman et al., exponential smoothing state-space (ETS) framework.
