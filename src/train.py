"""
Train the forecasting artifact and pickle it to pickle/model.pkl.

The pickle stores ONLY learned, transferable structure:
  - per-segment seasonal shapes (dow / month multipliers)
  - per-segment regime-aware calibration tables (out-of-sample error ratios)
  - per-segment budget-response curves (a, b, marginal ROAS)
  - metadata (segments, horizons, training span, schema version)

The current LEVEL of the business is intentionally NOT baked in; it is recomputed
from whatever history is in data/ at prediction time. So we satisfy the brief's
"do not retrain" rule while still adapting the forecast to the latest data.

Run:  python src/train.py --data-dir ./data --out ./pickle/model.pkl
"""
import argparse
import pickle
import sys
import numpy as np
import pandas as pd

import ingest
import forecast_stat as fc
import budget_response as br

SCHEMA_VERSION = "1.0"
MIN_NONZERO = 40  # a segment needs at least this many non-zero revenue days to model


def _segment_frames(df: pd.DataFrame):
    """Yield (segment_name, frame) for channel-level and channel:type-level segments."""
    for ch, g in df.groupby("channel"):
        yield f"{ch}", g
    for (ch, ct), g in df.groupby(["channel", "campaign_type"]):
        yield f"{ch}:{ct}", g


def fit_segment(name, g):
    rev = fc.to_daily(g, "revenue")
    spd = fc.to_daily(g, "spend")
    if len(rev) < fc._MIN_TRAIN or (rev > 0).sum() < MIN_NONZERO:
        return None
    rev_model = fc.SegmentModel(name + "|rev").fit(rev)
    spd_model = fc.SegmentModel(name + "|spend").fit(spd)
    curve = br.fit_curve(g)
    return {"rev": rev_model, "spend": spd_model, "curve": curve}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="./pickle/model.pkl")
    args = ap.parse_args()

    np.random.seed(11)
    df = ingest.load_normalized(args.data_dir)
    rep = ingest.validate(df)
    print(f"[train] ingested {rep['rows']} rows, {rep['n_campaigns']} campaigns, "
          f"{rep['date_min']}..{rep['date_max']}")

    segments = {}
    total = fit_segment("TOTAL", df)          # blended all-channel series
    if total is not None:
        segments["TOTAL"] = total
        print(f"[train] fit {'TOTAL':24s} blended revenue+spend")
    for name, g in _segment_frames(df):
        fitted = fit_segment(name, g)
        if fitted is not None:
            segments[name] = fitted
            c = fitted["curve"]
            tag = f"b={c['b']} marg_roas={c['marginal_roas']} ({c['headroom']})" if c else "no-curve"
            print(f"[train] fit {name:24s} {tag}")

    artifact = {
        "schema_version": SCHEMA_VERSION,
        "trained_on": {"date_min": rep["date_min"], "date_max": rep["date_max"]},
        "horizons": list(fc.HORIZONS),
        "conf": 0.80,
        "segments": segments,
        "channels": rep["channels"],
    }
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(artifact, f, protocol=4)
    print(f"[train] wrote {args.out}  ({len(segments)} segments)")


if __name__ == "__main__":
    sys.path.insert(0, "src")
    main()
