# Case-Doc Compliance Map

How this submission satisfies the AIgnition project brief and the submission guide.

## Forecasting requirements (brief: "Challenge Description" + "Constraints")

| Requirement | Status | Where |
|---|---|---|
| Probabilistic forecast of ecommerce revenue (aggregate of Google + MS + Meta) | ✅ | `level=total, metric=revenue` rows |
| Probabilistic forecast of blended ROAS | ✅ | `level=total, metric=roas` rows |
| Channel-level revenue contribution + ROAS ranges | ✅ | `level=channel` rows |
| Campaign-type revenue + ROAS ranges | ✅ | `level=campaign_type` rows |
| Campaign-level revenue + ROAS ranges | ✅ | `level=campaign` rows |
| Planning windows of 30 / 60 / 90 days | ✅ engine supports all three; current build ships **60-day** (set `HORIZONS` in `src/forecast.py` to emit 30/90) | `horizon_days` |
| Uses Google / MS / Meta conversion data | ✅ | `src/ingest.py` |
| Campaign-type forecasting considers seasonality | ✅ | month factors in `src/forecast.py` |
| Forecast revenue at different media budgets | ✅ | `src/budget_response.py` + dashboard simulator |
| AI-assisted causal inference via LLM API | ✅ | `src/insights.py` (OpenAI) |
| Aggregate-period forecasts, not daily | ✅ | horizon totals, not per-day |
| Probabilistic ranges, not single values | ✅ | every row has P10/P50/P90 |
| Revenue and ROAS are the primary metrics | ✅ | `metric ∈ {revenue, roas}` |
| Existing attribution treated as source of truth | ✅ | no MMM / custom attribution; values used as-is |

## Deliverables (brief: "Deliverables")

| Deliverable | Status | Where |
|---|---|---|
| 1. Working prototype (ingest, validate, budget input, probabilistic forecasts, multi-level outputs, AI summaries) | ✅ | `run.sh`, `src/`, `app.py` |
| 2. Technical documentation (methodology, model selection, preprocessing, assumptions, limitations, AI strategy) | ✅ | `docs/TECHNICAL.md` |
| 3. Architecture overview (frontend, backend, pipeline, LLM workflow) | ✅ | `docs/ARCHITECTURE.md` |
| 4. Demo workflow (ingestion, forecast, budget sim, AI insights) | ✅ | `docs/DEMO.md` |

## Submission guide (the automated scoring contract)

| Requirement | Status |
|---|---|
| `run.sh` at root, accepts DATA_DIR / MODEL_PATH / OUTPUT_PATH with defaults | ✅ |
| End-to-end in one invocation (features + predict) | ✅ |
| `requirements.txt` with pinned versions | ✅ |
| Trained model committed under `pickle/model.pkl`, loads cleanly | ✅ (pure numpy/pandas — no version-mismatch risk) |
| `data/` read dynamically (channel detected by columns, size-agnostic) | ✅ |
| Output written to OUTPUT_PATH, fresh each run | ✅ |
| Deterministic, seeded, no network at run time | ✅ |
| No absolute paths, no prompts | ✅ |

## Evaluation-criteria alignment (brief: "Evaluation Criteria")

- **Technical soundness** — seasonal + R²-gated drift model; intervals calibrated against real walk-forward error; backtested across multiple date ranges.
- **Practical relevance** — channel/type/campaign forecasts, marginal-ROAS budget guidance, scale-up/pull-back verdicts aligned to real agency decisions.
- **AI integration** — LLM narrates a deterministic evidence brief (no invented numbers); rule-based fallback.
- **Product thinking** — single-command pipeline + interactive dashboard; clear P10/P50/P90 communication; explicit confidence/regime flags.
- **Engineering quality** — pure-stdlib-ish deps, deterministic, documented, version-safe pickle.

## Honest limitations (stated, not hidden)

- Q4 holiday transition is hard with only two cycles in the data; forecasts there are flagged low-confidence with wide bands and can still under-cover the spike. The intended mitigation is the budget-input workflow (feed the planned holiday budget so the response curve lifts the forecast).
- Point accuracy on arbitrary historical windows is modest (~30–50% at channel level in stable months); the value is in the calibrated range, which holds ~75–80% of the time in stable months.
- Bing is sparse/volatile (~1% of revenue) and best read as a low-confidence, wide range.
