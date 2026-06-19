"""
Theta method + damped-trend ETS candidate model for the revenue bake-off.

Design
------
Daily revenue carries a strong YEARLY cycle, so a daily-frequency seasonal model
is intractable. Inside model_fn we resample the daily training history to a
WEEKLY series (weeks ending Sunday), fit on a log1p scale to tame the spiky Q4
peaks, forecast enough weeks to cover H days, spread the weekly path to a daily
rate and integrate over exactly H days to get the H-day SUM.

Two base learners are combined:

1. Theta method  (statsmodels.tsa.forecasting.theta.ThetaModel)
   Deseasonalized with period=52 when >= ~2 yearly cycles are available, else
   non-seasonal. The Theta method is the classic, hard-to-beat M3 benchmark; on
   this short/volatile history it tracks level + a discounted trend well.

2. Damped-trend ETS  (statsmodels ExponentialSmoothing, trend='add', damped)
   A damped additive trend on the log-weekly series. Damping prevents the trend
   from over-extrapolating on this short history.

Both are BLENDED with a seasonal-naive anchor (sum of the same H-day window one
year earlier), which stabilises the volatile TOTAL/Meta/Bing segments:

    base   = W_THETA * theta + W_ETS * ets_damped   (renormalised over available)
    p50    = ALPHA * base + (1 - ALPHA) * seasonal_naive

Fallbacks: short history / fit failure of a learner -> that learner is dropped;
if NEITHER learner nor the anchor is available -> mean of the last H days.

Probabilistic band
------------------
p10 = p50 * BAND_LO, p90 = p50 * BAND_HI with FIXED, globally-calibrated factors
chosen on the backtest so Total+Google stable coverage sits near 80%. The factors
are constants (asymmetric, since revenue is right-skewed) and are NOT tuned per
test window.
"""
import warnings
import numpy as np
import pandas as pd

warnings.simplefilter("ignore")
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# --- point-forecast blend ---
ALPHA = 0.25              # weight on (theta+ets) blend vs the seasonal-naive anchor
W_THETA = 0.4             # weight of theta within the model blend
W_ETS = 0.6               # weight of damped-ETS within the model blend
MIN_WEEKS_SEASONAL = 100  # need ~2 full yearly cycles before deseasonalising at period 52
SEASONAL_PERIODS = 52
MIN_WEEKS_FIT = 12        # below this we can't meaningfully fit either learner

# --- globally-calibrated probabilistic band (multiplicative on p50) ---
BAND_LO = 0.60
BAND_HI = 1.75


def _to_weekly(train: pd.Series) -> pd.Series:
    """Resample daily revenue to full weekly sums (weeks ending Sunday)."""
    w = train.resample("W-SUN").sum()
    if len(w) >= 3:
        last_full = train.index[-1].weekday() == 6
        w = w.iloc[1:] if last_full else w.iloc[1:-1]
    return w


def _weeks_needed(H: int) -> int:
    return int(np.ceil(H / 7.0)) + 1


def _path_to_total(fc: np.ndarray, H: int):
    """Spread a weekly forecast path to a daily rate and sum over H days."""
    fc = np.clip(np.asarray(fc, dtype=float), 0.0, None)
    if not np.all(np.isfinite(fc)) or fc.sum() <= 0:
        return None
    daily_rate = np.repeat(fc / 7.0, 7)[:H]
    if len(daily_rate) < H:
        daily_rate = np.concatenate(
            [daily_rate, np.full(H - len(daily_rate), daily_rate[-1])]
        )
    v = float(daily_rate.sum())
    return v if (np.isfinite(v) and v > 0) else None


def _seasonal_naive(train: pd.Series, H: int) -> float:
    end = train.index[-1]
    ly0 = end - pd.Timedelta(days=365) + pd.Timedelta(days=1)
    ly1 = ly0 + pd.Timedelta(days=H - 1)
    seg = train.loc[ly0:ly1]
    base = float(seg.sum()) if len(seg) else float(train.tail(H).sum())
    return base if base > 0 else float(train.tail(H).sum())


def _theta(w: pd.Series, H: int):
    """Theta forecast of the H-day total from the weekly series; None on failure."""
    if len(w) < MIN_WEEKS_FIT or (w < 0).any():
        return None
    wl = np.log1p(w.reset_index(drop=True))
    deseason = len(w) >= MIN_WEEKS_SEASONAL
    try:
        tm = ThetaModel(
            wl,
            period=SEASONAL_PERIODS if deseason else None,
            deseasonalize=deseason,
            use_test=False,
        )
        res = tm.fit()
        fc = np.expm1(np.asarray(res.forecast(_weeks_needed(H)), dtype=float))
        return _path_to_total(fc, H)
    except Exception:
        return None


def _ets_damped(w: pd.Series, H: int):
    """Damped additive-trend ETS forecast of the H-day total; None on failure."""
    if len(w) < MIN_WEEKS_FIT or (w < 0).any():
        return None
    wl = np.log1p(w)
    seasonal = "add" if len(w) >= MIN_WEEKS_SEASONAL and (w > 0).all() else None
    sp = SEASONAL_PERIODS if seasonal else None
    try:
        res = ExponentialSmoothing(
            wl, trend="add", damped_trend=True,
            seasonal=seasonal, seasonal_periods=sp,
            initialization_method="estimated",
        ).fit(optimized=True, use_brute=False)
        fc = np.expm1(np.asarray(res.forecast(_weeks_needed(H)), dtype=float))
        return _path_to_total(fc, H)
    except Exception:
        return None


def theta_model(train: pd.Series, H: int):
    train = train.asfreq("D").fillna(0.0)
    w = _to_weekly(train)

    anchor = _seasonal_naive(train, H)
    theta = _theta(w, H)
    ets = _ets_damped(w, H)

    parts, weights = [], []
    if theta is not None:
        parts.append(theta); weights.append(W_THETA)
    if ets is not None:
        parts.append(ets); weights.append(W_ETS)

    if parts:
        weights = np.asarray(weights, dtype=float)
        base = float(np.dot(parts, weights / weights.sum()))
        p50 = ALPHA * base + (1.0 - ALPHA) * anchor
    else:
        p50 = anchor

    if not np.isfinite(p50) or p50 <= 0:
        p50 = float(train.tail(H).sum())
    if not np.isfinite(p50) or p50 <= 0:
        p50 = float(train.tail(min(len(train), H)).mean() * H)

    return p50 * BAND_LO, p50, p50 * BAND_HI


if __name__ == "__main__":
    from harness import print_summary
    print_summary(theta_model, label="Theta",
                  names=("TOTAL", "Google", "Meta", "Bing"))
