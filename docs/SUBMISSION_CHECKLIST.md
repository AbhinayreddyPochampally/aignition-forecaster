# Submission Checklist & Deliverables

Verification against the Hackathon Submission Guide, with the reasoning and the
evidence behind each item. Every check below was run on a **fresh clone** that
mirrors what the grading pipeline does (clone → install → drop data into `data/` →
`./run.sh` → read `output/predictions.csv`).

## A. Submission-guide checklist (Section 9)

| # | Requirement | Status | Evidence / reasoning |
|---|---|---|---|
| 1 | Repo on GitHub, public | ⚠️ you do this | Push from your machine (commands below); set visibility to public. |
| 2 | `run.sh` at root, executable, end-to-end in one command | ✅ | `run.sh` is at the root, `chmod +x`, and runs feature-gen + predict in one invocation. |
| 3 | `run.sh` accepts DATA_DIR, MODEL_PATH, OUTPUT_PATH (with defaults) | ✅ | Tested both `./run.sh ./data ./pickle/model.pkl ./output/predictions.csv` and `bash run.sh` (no args) — both write output. |
| 4 | `data/` exists and code reads it dynamically | ✅ | Channel is detected by **column signature, not filename**, so renamed/resized files still load; row count is not assumed. |
| 5 | Trained model committed under `pickle/`, loads cleanly | ✅ | `pickle/model.pkl` unpickles to 11 segments × 3 horizons. It stores light metadata + calibration only, so there is no version-mismatch risk. |
| 6 | `requirements.txt` pins every version | ✅ | `pandas==2.3.3`, `numpy==2.2.6`, `statsmodels==0.14.2`, `scipy==1.13.1` — all pinned. |
| 7 | Output written to OUTPUT_PATH in the documented format | ✅ | 245 rows: levels {total, channel, campaign_type, campaign} × {30,60,90} × {revenue, roas}, each with p10/p50/p90, regime, confidence. |
| 8 | Ran full sequence on a fresh clone → valid output | ✅ | Fresh-clone test (no `output/`, `features.csv`, `__pycache__`, `.git`) produced a valid 245-row file. |
| 9 | No absolute paths, no prompts, no internet at run time | ✅ | Source grep: no absolute paths (only git-ignored `.pyc` bytecode embeds build paths). No network imports in the scored path. No interactive prompts. Seeded + deterministic (identical output hash across runs). |

Note: the LLM/OpenAI insight layer is intentionally **outside** `run.sh`, so the scored
run stays fully offline. `.env` (your API key) is git-ignored and will not be pushed.

## B. Brief deliverables (Section "Deliverables")

| Deliverable | Where |
|---|---|
| 1. Working prototype (ingest, validate, budget input, probabilistic forecasts, multi-level outputs, AI summaries) | `run.sh`, `src/`, `app.py` |
| 2. Technical documentation (methodology, model selection, preprocessing, assumptions, limitations, AI strategy) | `docs/AIgnition_Technical_Documentation.docx`, `docs/TECHNICAL.md` |
| 3. Architecture overview (frontend, backend, pipeline, LLM workflow) | `docs/ARCHITECTURE.md` |
| 4. Demo workflow (ingestion, forecast, budget sim, AI insights) | `docs/DEMO.md`, dashboard `app.py` |
| Product & design (workflow, usability, communicating forecasts) | `docs/PRODUCT_AND_DESIGN.md` |
| Requirement-by-requirement compliance map | `docs/COMPLIANCE.md` |
| Model bake-off evidence (all models/combinations tested) | `bench/` |

## C. What you submit (Section 10)

1. Public GitHub repository URL: `https://github.com/<your-username>/aignition-forecaster`
2. Exact command to run:
   ```
   ./run.sh ./data ./pickle/model.pkl ./output/predictions.csv
   ```
3. Team name, team members, college name: _(fill in)_
4. Email to **sunitha.k@netelixir.us** by **19 July 2026, 10:00 PM IST**.

## D. Push & final clean-clone test (run on your machine)

```powershell
cd "C:\Users\VICTUS\Desktop\Case Comp- June\aignition-forecaster"
Remove-Item -Recurse -Force .git        # remove the partial .git
git init; git add -A
git status                              # confirm .env is NOT listed
git commit -m "AIgnition probabilistic revenue & ROAS forecaster"
git remote add origin https://github.com/<your-username>/aignition-forecaster.git
git branch -M main; git push -u origin main
```

Then the grader's own test, on a throwaway clone:

```bash
git clone https://github.com/<your-username>/aignition-forecaster.git fresh && cd fresh
pip install -r requirements.txt
./run.sh ./data ./pickle/model.pkl ./output/predictions.csv
# confirm output/predictions.csv is written with 245 rows
```

## E. Final housekeeping

- Delete the `bench/_*.py` scratch files locally if you want a tidy repo (they are now git-ignored, so they won't be pushed anyway).
- **Rotate the OpenAI API key** that was shared earlier, before any public use.
- Confirm with the organizers whether the held-out test set uses these three ad-platform CSVs or separate GA4/Shopify exports (so the ingest schema matches).
