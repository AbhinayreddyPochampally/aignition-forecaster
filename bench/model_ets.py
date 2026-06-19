"""
ETS / Holt-Winters candidate model for the revenue bake-off.

Design
------
The daily revenue series carry a strong YEARLY cycle. Holt-Winters at a daily
frequency (period=365) is impractical, so inside model_fn we resample the daily
training history to a WEEKLY series and fit statsmodels' ExponentialSmoothing
with seasonal_periods=52 (additive seasonal, on a log1p scale to tame the spiky
Q4 peaks; no trend, which on this short/volatile history only over-extrapolates).

Because the data span only ~2.4 years, a 52-week seasonal HW can only be
*reliably* estimated once we have >= ~2 full cycles (>=105 weeks). For shorter
windows the seasonal estimate from a single cycle is noisy, so we fall back to a
seasonal-naive anchor (sum of the same H-day window one year earlier). Where HW
is reliable we BLEND it with that anchor (it sharpens Google in particular but
the volatile TOTAL needs the anchor's stability):

    p50 = ALPHA * HW + (1 - ALPHA) * seasonal_naive          (ALPHA = 0.35)

Forecasting: HW forecasts the weeks needed to cover H days; the weekly path is
spread to a daily rate and integrated over exactly H days to get the H-day total.

Fallbacks: short history / fit failure -> seasonal-naive; if that is unavailable
-> mean of the last H days.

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
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# --- point-forecast blend ---
ALPHA = 0.35              # weight on the HW forecast vs the seasonal-naive anchor
MIN_WEEKS_SEASONAL = 105  # need ~2 full yearly cycles for a reliable 52-wk seasonal fit
SEASONAL_PERIODS = 52

# --- globally-calibrated probabilistic band (multiplicative on p50) ---
BAND_LO = 0.50
BAND_HI = 2.10


def _to_weekly(train: pd.Series) -> pd.Series:
    """Resample daily revenue to full weekly sums (weeks ending Sunday)."""
    w = train.resample("W-SUN").sum()
    if len(w) >= 3:
        # drop the partial first week; drop the last week only if it's partial
        last_full = train.index[-1].weekday() == 6
        w = w.iloc[1:] if last_full else w.iloc[1:-1]
    return w


def _seasonal_naive(train: pd.Series, H: int) -> float:
    end = train.index[-1]
    ly0 = end - pd.Timedelta(days=365) + pd.Timedelta(days=1)
    ly1 = ly0 + pd.Timedelta(days=H - 1)
    seg = train.loc[ly0:ly1]
    base = float(seg.sum()) if len(seg) else float(train.tail(H).sum())
    return base if base > 0 else float(train.tail(H).sum())


def _holt_winters(train: pd.Series, H: int):
    """Log-additive seasonal Holt-Winters on the weekly series; None if unreliable."""
    w = _to_weekly(train)
    if len(w) < MIN_WEEKS_SEASONAL or (w <= 0).any():
        return None
    wl = np.log1p(w)
    try:
        res = ExponentialSmoothing(
            wl, trend=None, seasonal="add",
            seasonal_periods=SEASONAL_PERIODS,
            initialization_method="estimated",
        ).fit(optimized=True, use_brute=False)
        n_weeks = int(np.ceil(H / 7.0)) + 1
        fc = np.clip(np.expm1(np.asarray(res.forecast(n_weeks), dtype=float)), 0.0, None)
        if not np.all(np.isfinite(fc)) or fc.sum() <= 0:
            return None
        daily_rate = np.repeat(fc / 7.0, 7)[:H]
        if len(daily_rate) < H:
            daily_rate = np.concatenate(
                [daily_rate, np.full(H - len(daily_rate), daily_rate[-1])]
            )
        v = float(daily_rate.sum())
        return v if (np.isfinite(v) and v > 0) else None
    except Exception:
        return None


def ets_model(train: pd.Series, H: int):
    train = train.asfreq("D").fillna(0.0)

    anchor = _seasonal_naive(train, H)
    hw = _holt_winters(train, H)

    if hw is None:
        p50 = anchor
    else:
        p50 = ALPHA * hw + (1.0 - ALPHA) * anchor

    if not np.isfinite(p50) or p50 <= 0:
        p50 = float(train.tail(H).sum())
    if not np.isfinite(p50) or p50 <= 0:
        p50 = float(train.tail(min(len(train), H)).mean() * H)

    return p50 * BAND_LO, p50, p50 * BAND_HI


if __name__ == "__main__":
    from harness import print_summary
    print_summary(ets_model, label="ETS/Holt-Winters")
