"""
Seasonal-decomposition (STL) candidate model for the revenue bake-off.

Design
------
The daily revenue series carry a strong YEARLY cycle. Daily-frequency seasonal
models (period=365) are impractical on ~2.4 years of spiky data, so we resample
the daily training history to a WEEKLY series (weeks ending Sunday) and work on a
log1p scale to tame the Q4 peaks.

Decomposition path (used when >= ~2 full yearly cycles are available, i.e.
>= MIN_WEEKS_STL weeks):
    1. STL(period=52, robust) decomposes the log-weekly series into
       trend + yearly seasonal + remainder.
    2. The seasonal component is treated as a fixed 52-week yearly index; the
       future seasonal path is read straight off the last full cycle.
    3. The deseasonalized series (trend + remainder) is forecast with a fast
       ETS (additive damped trend, no seasonal) on the weekly cadence. ARIMA is
       available as a fallback if ETS fails.
    4. We reseasonalize (add the seasonal index back), expm1, spread each weekly
       total to a daily rate, and integrate over exactly H days.

For shorter windows STL's single-cycle seasonal estimate is unreliable, so we
fall back to a year-over-year seasonal-naive anchor (sum of the same H-day window
one year earlier, optionally scaled by recent YoY growth).

Point-forecast blend: where STL is reliable we BLEND it with the YoY anchor:
    p50 = ALPHA * STL + (1 - ALPHA) * yoy_anchor
The anchor stabilises the volatile TOTAL; STL sharpens the smoother channels.

Probabilistic band
------------------
p10 = p50 * BAND_LO, p90 = p50 * BAND_HI with FIXED, globally-calibrated,
asymmetric factors (revenue is right-skewed) chosen on the backtest so that
Total+Google stable coverage sits near 80%. They are NOT tuned per window.

Fallbacks: short history / fit failure -> YoY seasonal-naive; if unavailable
-> mean of the last H days.
"""
import warnings
import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# --- decomposition / forecast config ---
STL_PERIOD = 52            # weekly series -> yearly cycle
MIN_WEEKS_STL = 104        # need ~2 full yearly cycles for a reliable seasonal fit
ALPHA = 0.45               # weight on STL forecast vs the YoY seasonal-naive anchor
RW = 56                    # recent window (days) for YoY growth ratio
RATIO_CLIP = (0.55, 1.8)   # clamp the YoY growth ratio

# --- globally-calibrated probabilistic band (multiplicative on p50) ---
BAND_LO = 0.52
BAND_HI = 2.05


def _to_weekly(train: pd.Series) -> pd.Series:
    """Resample daily revenue to full weekly sums (weeks ending Sunday)."""
    w = train.resample("W-SUN").sum()
    if len(w) >= 3:
        last_full = train.index[-1].weekday() == 6
        w = w.iloc[1:] if last_full else w.iloc[1:-1]
    return w


def _yoy_anchor(train: pd.Series, H: int) -> float:
    """Sum of the same H-day window one year ago, scaled by recent YoY growth."""
    end = train.index[-1]
    ly0 = end - pd.Timedelta(days=365) + pd.Timedelta(days=1)
    ly1 = ly0 + pd.Timedelta(days=H - 1)
    seg = train.loc[ly0:ly1]
    base = float(seg.sum())
    if len(seg) < H * 0.6 or base <= 0:
        return float(train.tail(H).mean() * H)
    now = float(train.tail(RW).sum())
    ly_recent = train.loc[end - pd.Timedelta(days=365 + RW - 1):end - pd.Timedelta(days=365)]
    den = float(ly_recent.sum())
    ratio = now / den if den > 0 else 1.0
    ratio = min(max(ratio, RATIO_CLIP[0]), RATIO_CLIP[1])
    v = base * ratio
    return v if (np.isfinite(v) and v > 0) else base


def _forecast_deseasonalized(deseason: np.ndarray, n_weeks: int):
    """Forecast the deseasonalized (log-scale) weekly series n_weeks ahead."""
    idx = pd.RangeIndex(len(deseason))
    sd = pd.Series(deseason, index=idx)
    # primary: damped-trend ETS (no seasonal -> seasonality already removed)
    try:
        res = ExponentialSmoothing(
            sd, trend="add", damped_trend=True, seasonal=None,
            initialization_method="estimated",
        ).fit(optimized=True, use_brute=False)
        fc = np.asarray(res.forecast(n_weeks), dtype=float)
        if np.all(np.isfinite(fc)):
            return fc
    except Exception:
        pass
    # fallback: ARIMA(1,1,1)
    try:
        from statsmodels.tsa.arima.model import ARIMA
        res = ARIMA(sd, order=(1, 1, 1)).fit()
        fc = np.asarray(res.forecast(n_weeks), dtype=float)
        if np.all(np.isfinite(fc)):
            return fc
    except Exception:
        pass
    # last resort: flat continuation
    return np.full(n_weeks, float(deseason[-1]))


def _stl_forecast(train: pd.Series, H: int):
    """STL-decompose log-weekly series, forecast remainder+trend, reseasonalize.
    Returns the H-day total, or None if unreliable."""
    w = _to_weekly(train)
    if len(w) < MIN_WEEKS_STL or (w <= 0).any():
        return None
    wl = np.log1p(w.values.astype(float))
    try:
        stl = STL(pd.Series(wl), period=STL_PERIOD, robust=True).fit()
    except Exception:
        return None

    seasonal = np.asarray(stl.seasonal, dtype=float)
    deseason = wl - seasonal  # trend + remainder on log scale

    n_weeks = int(np.ceil(H / 7.0)) + 1
    ds_fc = _forecast_deseasonalized(deseason, n_weeks)

    # future seasonal index: read off the last full 52-week cycle, phase-aligned
    last_cycle = seasonal[-STL_PERIOD:]
    if len(last_cycle) < STL_PERIOD:
        return None
    phase = len(seasonal) % STL_PERIOD
    seas_fc = np.array([last_cycle[(phase + k) % STL_PERIOD] for k in range(n_weeks)])

    fc_log = ds_fc + seas_fc
    fc = np.clip(np.expm1(fc_log), 0.0, None)
    if not np.all(np.isfinite(fc)) or fc.sum() <= 0:
        return None

    daily_rate = np.repeat(fc / 7.0, 7)[:H]
    if len(daily_rate) < H:
        daily_rate = np.concatenate([daily_rate, np.full(H - len(daily_rate), daily_rate[-1])])
    v = float(daily_rate.sum())
    return v if (np.isfinite(v) and v > 0) else None


def stl_model(train: pd.Series, H: int):
    train = train.asfreq("D").fillna(0.0)

    anchor = _yoy_anchor(train, H)
    stl = _stl_forecast(train, H)

    if stl is None:
        p50 = anchor
    else:
        p50 = ALPHA * stl + (1.0 - ALPHA) * anchor

    if not np.isfinite(p50) or p50 <= 0:
        p50 = float(train.tail(H).sum())
    if not np.isfinite(p50) or p50 <= 0:
        p50 = float(train.tail(min(len(train), H)).mean() * H)

    return p50 * BAND_LO, p50, p50 * BAND_HI


if __name__ == "__main__":
    from harness import print_summary
    print_summary(stl_model, label="STL-decomp",
                  names=("TOTAL", "Google", "Meta", "Bing"))
