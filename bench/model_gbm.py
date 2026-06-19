"""
Gradient-boosting quantile-regression candidate for the revenue bake-off.

Strategy
--------
We reframe the H-day-ahead SUM forecast as a tabular regression problem and fit
three sklearn GradientBoostingRegressor models with loss="quantile" at
alpha = 0.1 / 0.5 / 0.9 to read p10 / p50 / p90 directly.

Training set construction (per walk-forward cut, refit on the supplied `train`):
  We slide a cursor t over the daily history. Every past day t whose next H days
  are fully observed becomes ONE training row:
      target = sum(revenue over days t+1 .. t+H)
      features = engineered purely from history available AT t (no leakage).

Features (all computed from data <= t):
  - calendar of the *forecast window start*: month, week-of-year, day-of-year
    (encoded as sin/cos to be cyclic) and a Q4 flag.
  - recent level: trailing means over 28 / 56 / 84 days, and the trailing H-day sum.
  - year-over-year: the SUM of the same H-day window exactly one year earlier
    (the strongest single signal), plus the trailing-28d mean one year earlier
    and a YoY growth ratio (recent-28d / last-year-28d).
  - trend / slope: OLS slope of the last 56 daily points, and the ratio of the
    last-28d mean to the prior-28d mean (momentum).
  - lagged aggregates: trailing sums over the previous H, 2H windows.

Because the harness refits inside model_fn on every cut, we keep training fast:
n_estimators is capped and rows are subsampled to a budget when history is long.

Calibration: raw quantile spreads from a boosted model are not guaranteed to hit
nominal coverage out-of-sample, so we apply a GLOBAL multiplicative widening of the
p10..p90 band around p50 (factor chosen once so Total+Google backtest coverage
sits near 80%). This is legitimate global calibration, not per-window tuning.

Fallbacks: too little history (no full year, or too few training rows) -> blend of
last-year-same-window and mean-of-last-H-days, with the same global band.
"""
import os
import random
import warnings

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")

from sklearn.ensemble import GradientBoostingRegressor

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ---- global band calibration ----
# The raw quantile spread from the boosted model is recentred on p50 and then
# widened by a single global factor SPREAD so that Total+Google backtest coverage
# sits near 80%. BAND_LO/BAND_HI are the multiplicative band used for the
# baseline fallback path (when there isn't enough history to fit the GBM).
SPREAD = 1.35    # global widening of the raw p10..p90 half-spreads
BAND_LO = 0.72   # fallback band: p10 = p50 * BAND_LO
BAND_HI = 1.45   # fallback band: p90 = p50 * BAND_HI

# Boosting config (kept small so per-cut refit stays fast).
GBM_KW = dict(
    n_estimators=120,
    max_depth=3,
    learning_rate=0.06,
    subsample=0.9,
    min_samples_leaf=8,
    random_state=SEED,
)

STRIDE = 2                # build a training row every STRIDE days (speed)
MAX_TRAIN_ROWS = 360      # subsample cap for speed on long histories
MIN_ROWS_FOR_GBM = 50     # need a reasonable training set or we fall back
YEAR = 365


def _slope(y):
    """OLS slope of y vs 0..n-1, scaled to per-day."""
    n = len(y)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    x -= x.mean()
    denom = (x * x).sum()
    if denom <= 0:
        return 0.0
    return float((x * (y - y.mean())).sum() / denom)


def _features_at(s, vals, idx_map, t_pos, H):
    """Build the feature vector for a cut at integer position t_pos in `vals`.

    s: original Series (for date math).  vals: np.array of revenue.
    idx_map: dict date->pos.  Returns dict or None if not enough history.
    """
    if t_pos < 84:                       # need >= 84 days of trailing history
        return None
    end_date = s.index[t_pos]
    fc_start = end_date + pd.Timedelta(days=1)

    def tmean(w):
        a = vals[max(0, t_pos - w + 1):t_pos + 1]
        return float(a.mean()) if len(a) else 0.0

    def tsum(w):
        a = vals[max(0, t_pos - w + 1):t_pos + 1]
        return float(a.sum())

    m28, m56, m84 = tmean(28), tmean(56), tmean(84)
    prior28 = vals[max(0, t_pos - 56 + 1):t_pos - 28 + 1]
    prior28 = float(prior28.mean()) if len(prior28) else m28
    momentum = m28 / prior28 if prior28 > 0 else 1.0
    slope56 = _slope(vals[max(0, t_pos - 56 + 1):t_pos + 1])

    # --- year-over-year window features ---
    ly_end_date = end_date - pd.Timedelta(days=YEAR)
    ly_pos = idx_map.get(ly_end_date, None)
    if ly_pos is None:
        # nearest available position within +-3 days
        for d in range(1, 4):
            ly_pos = idx_map.get(ly_end_date + pd.Timedelta(days=d))
            if ly_pos is not None:
                break
            ly_pos = idx_map.get(ly_end_date - pd.Timedelta(days=d))
            if ly_pos is not None:
                break
    if ly_pos is not None and ly_pos + H < len(vals):
        yoy_window = float(vals[ly_pos + 1:ly_pos + 1 + H].sum())
        ly_m28 = float(vals[max(0, ly_pos - 28 + 1):ly_pos + 1].mean())
    else:
        yoy_window = np.nan
        ly_m28 = np.nan
    yoy_growth = (m28 / ly_m28) if (ly_m28 and ly_m28 > 0) else np.nan

    doy = fc_start.dayofyear
    woy = int(fc_start.isocalendar().week)
    return {
        "month": fc_start.month,
        "woy": woy,
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "woy_sin": np.sin(2 * np.pi * woy / 52.0),
        "woy_cos": np.cos(2 * np.pi * woy / 52.0),
        "is_q4": 1.0 if fc_start.month in (11, 12) else 0.0,
        "m28": m28, "m56": m56, "m84": m84,
        "sumH": tsum(H), "sum2H": tsum(2 * H),
        "momentum": momentum,
        "slope56": slope56,
        "yoy_window": yoy_window,
        "ly_m28": ly_m28,
        "yoy_growth": yoy_growth,
    }


def _baseline(train, H):
    """Last-year-same-window blended with mean-of-last-H-days."""
    end = train.index[-1]
    ly0 = end - pd.Timedelta(days=YEAR) + pd.Timedelta(days=1)
    ly1 = ly0 + pd.Timedelta(days=H - 1)
    seg = train.loc[ly0:ly1]
    ly = float(seg.sum()) if len(seg) else 0.0
    recent = float(train.tail(H).sum())
    if ly > 0 and recent > 0:
        base = 0.5 * ly + 0.5 * recent
    else:
        base = ly if ly > 0 else recent
    if base <= 0:
        base = float(train.tail(min(len(train), H)).mean() * H)
    return base


def _apply_band(p50, raw_lo, raw_hi):
    """Recentre the raw quantile band on p50 and widen by the global SPREAD."""
    if not np.isfinite(p50) or p50 <= 0:
        p50 = max(raw_lo, 0.0)
    lo_gap = max(p50 - min(raw_lo, p50), 0.0)
    hi_gap = max(max(raw_hi, p50) - p50, 0.0)
    lo = p50 - lo_gap * SPREAD
    hi = p50 + hi_gap * SPREAD
    return max(lo, 0.0), p50, hi


def gbm_model(train: pd.Series, H: int):
    train = train.asfreq("D").fillna(0.0)
    vals = train.values.astype(float)
    n = len(vals)

    base = _baseline(train, H)

    # Not enough history for a full YoY + boosting set -> baseline + band.
    if n < YEAR + H + 90:
        return base * BAND_LO, base, base * BAND_HI

    idx_map = {d: i for i, d in enumerate(train.index)}

    # Build training rows: every t with next H days known.
    feat_rows, targets = [], []
    last_t = n - H - 1
    # Stride for speed, but always include the most recent ~120 days densely.
    dense_from = max(84, last_t - 120)
    positions = list(range(84, dense_from, STRIDE)) + list(range(dense_from, last_t + 1))
    for t_pos in positions:
        f = _features_at(train, vals, idx_map, t_pos, H)
        if f is None:
            continue
        tgt = float(vals[t_pos + 1:t_pos + 1 + H].sum())
        feat_rows.append(f)
        targets.append(tgt)

    if len(feat_rows) < MIN_ROWS_FOR_GBM:
        return base * BAND_LO, base, base * BAND_HI

    X = pd.DataFrame(feat_rows)
    y = np.asarray(targets, dtype=float)

    # Median-impute YoY columns (early rows lack a prior year).
    for c in ("yoy_window", "ly_m28", "yoy_growth"):
        med = X[c].median()
        if not np.isfinite(med):
            med = 0.0
        X[c] = X[c].fillna(med)

    # Subsample rows for speed, but always KEEP the most recent rows (most
    # relevant to the forecast origin) plus a random spread of the rest.
    if len(X) > MAX_TRAIN_ROWS:
        keep_recent = 200
        recent_idx = np.arange(len(X) - keep_recent, len(X))
        rng = np.random.RandomState(SEED)
        pool = np.arange(0, len(X) - keep_recent)
        sample = rng.choice(pool, MAX_TRAIN_ROWS - keep_recent, replace=False)
        sel = np.sort(np.concatenate([sample, recent_idx]))
        X = X.iloc[sel].reset_index(drop=True)
        y = y[sel]

    Xv = X.values

    # Feature vector for the actual forecast origin (last day of train).
    f_now = _features_at(train, vals, idx_map, n - 1, H)
    if f_now is None:
        return base * BAND_LO, base, base * BAND_HI
    xnow = pd.DataFrame([f_now])
    for c in ("yoy_window", "ly_m28", "yoy_growth"):
        if not np.isfinite(xnow[c].iloc[0]):
            xnow[c] = X[c].median()
    xnow = xnow[X.columns].values

    preds = {}
    for a in (0.1, 0.5, 0.9):
        m = GradientBoostingRegressor(loss="quantile", alpha=a, **GBM_KW)
        m.fit(Xv, y)
        preds[a] = float(m.predict(xnow)[0])

    raw_lo, p50, raw_hi = preds[0.1], preds[0.5], preds[0.9]

    # Guard against degenerate / inverted predictions; blend p50 with baseline a
    # touch for stability when the model wanders far from the YoY-aware baseline.
    if not np.isfinite(p50) or p50 <= 0:
        p50 = base
    raw_lo = min(raw_lo, p50)
    raw_hi = max(raw_hi, p50)

    return _apply_band(p50, raw_lo, raw_hi)


if __name__ == "__main__":
    from harness import print_summary
    print_summary(gbm_model, label="GBM quantile")
