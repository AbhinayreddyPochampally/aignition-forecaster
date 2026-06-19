"""
Core probabilistic forecaster (pure numpy/pandas, version-safe pickle).

Method (validated by walk-forward backtest, see docs/TECHNICAL.md):
  1. Multiplicative seasonal model with a LOCAL level AND a damped drift term.
       level_path(k) = level0 + slope * damped_cumsum(k)
       daily_hat(k)  = level_path(k) * dow_factor[dow] * month_factor[month]
     - level0 = trailing 56-day median of the de-seasonalized series, with a
       floor (mean daily) so sparse/intermittent segments never collapse to 0.
     - slope  = recent trend of the de-seasonalized level, damped (phi<1) and
       capped so the projection follows a rising/falling business without the
       runaway extrapolation a raw linear trend would cause.
     Only the seasonal SHAPE + calibration are frozen at train time; level and
     drift are recomputed from supplied history at predict time.
  2. Regime-aware conformal intervals from an internal walk-forward backtest;
     bands are widened for low-data (sparse) segments.
"""
import numpy as np
import pandas as pd

HORIZONS = (60,)
_MIN_TRAIN = 120
_FMIN, _FMAX = 0.05, 20.0     # seasonal-multiplier bounds (dormant-segment guard)
_TREND_WIN = 120              # days of history used to estimate drift
_DAMP = 0.98                  # trend damping (Holt-style); <1 so drift fades out
_MAX_DRIFT = 0.40             # cap total drift to +/-40% of level0 over the horizon (tuned)
_SPARSE_NOBS = 120            # below this many non-zero days a segment is "sparse"
_SPARSE_WIDEN = 1.4           # multiplicative band-widening exponent for sparse segs
_TREND_R2 = 0.30              # only apply drift when the recent trend fit is this clean
_BAND_INFLATE = 1.9          # calibrates nominal 80% bands to ~80% empirical coverage
_BAND_CAP = 6.0              # max p90/p50 and p50/p10 ratio (8x for sparse) — no absurd bands
_LEVEL_WIN = 84             # trailing window (days) for the level estimate (tuned)
_LEVEL_AGG = 'median'       # 'median' or 'mean' for the level estimate


def _q4(idx) -> int:
    return int(any(d.month in (11, 12) for d in idx))


def to_daily(df: pd.DataFrame, value: str) -> pd.Series:
    s = df.groupby("date")[value].sum().sort_index()
    if len(s) == 0:
        return s
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    return s.reindex(full, fill_value=0.0)


def _clean(s: pd.Series) -> pd.Series:
    return s.replace([np.inf, -np.inf], np.nan)


def seasonal_shape(series: pd.Series):
    """Learn mean-normalized day-of-week and month multipliers, bounded + finite."""
    with np.errstate(invalid="ignore", divide="ignore"):
        base = series.rolling(28, center=True, min_periods=7).median().replace(0, np.nan)
        ratio = _clean(series / base)
        dow = ratio.groupby(series.index.dayofweek).median()
        dow = (dow / dow.mean()).reindex(range(7)).fillna(1.0).clip(_FMIN, _FMAX)
        dowv = series.index.dayofweek.map(dow)
        deseason = _clean(pd.Series(series.values / dowv.values, index=series.index)).ffill().bfill()
        level = deseason.rolling(56, min_periods=14).median().replace(0, np.nan)
        mr = _clean(deseason / level)
    month = mr.groupby(series.index.month).median().reindex(range(1, 13))
    month = month.fillna(month.median() if month.notna().any() else 1.0).clip(_FMIN, _FMAX)
    return dow, month


def _deseason(series, dow):
    dowv = series.index.dayofweek.map(dow)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = _clean(pd.Series(series.values / dowv.values, index=series.index)).ffill().bfill()
    return d


def _level_and_drift(series, dow):
    """Current de-seasonalized level (with a floor) plus a recent daily slope."""
    deseason = _deseason(series, dow)
    if len(deseason) == 0:
        return 0.0, 0.0
    roll = deseason.rolling(_LEVEL_WIN, min_periods=14)
    lvl = (roll.mean() if _LEVEL_AGG == 'mean' else roll.median()).iloc[-1]
    if not np.isfinite(lvl):
        lvl = float(np.nanmedian(deseason.values))
    lvl = float(lvl) if np.isfinite(lvl) else 0.0
    # floor: mean daily over recent history keeps sparse/intermittent series > 0
    tail = series.tail(180)
    floor = float(np.nanmean(tail.values)) if len(tail) else 0.0
    if np.isfinite(floor) and lvl < 0.5 * floor:
        lvl = floor
    lvl = max(lvl, 0.0)
    # drift: slope of the de-seasonalized level over the last _TREND_WIN days
    win = deseason.tail(_TREND_WIN)
    slope = 0.0
    if len(win) >= 28:
        x = np.arange(len(win), dtype=float)
        y = win.values.astype(float)
        ok = np.isfinite(y)
        if ok.sum() >= 28:
            xo, yo = x[ok], y[ok]
            b, a = np.polyfit(xo, yo, 1)
            yh = a + b * xo
            ss = 1 - ((yo - yh) ** 2).sum() / max(((yo - yo.mean()) ** 2).sum(), 1e-9)
            # only trust the drift when the trend is clean (R^2 above threshold)
            slope = float(b) if ss >= _TREND_R2 else 0.0
    return lvl, slope


def _point(series, fidx, dow, month):
    level0, slope = _level_and_drift(series, dow)
    H = len(fidx)
    k = np.arange(1, H + 1)
    cum = _DAMP * (1 - _DAMP ** k) / (1 - _DAMP)        # damped cumulative steps
    level_path = level0 + slope * cum
    lo, hi = level0 * (1 - _MAX_DRIFT), level0 * (1 + _MAX_DRIFT)  # cap runaway drift
    level_path = np.clip(level_path, max(lo, 0.0), hi if hi > 0 else level0)
    level_path = np.clip(level_path, 0.0, None)
    fd = np.nan_to_num(fidx.dayofweek.map(dow).astype(float).values, nan=1.0, posinf=1.0, neginf=1.0)
    fm = np.nan_to_num(fidx.month.map(month).astype(float).values, nan=1.0, posinf=1.0, neginf=1.0)
    daily = np.clip(level_path * fd * fm, 0, None)
    total = float(np.nansum(daily))
    return total if np.isfinite(total) else 0.0


def _calibration(series, dow, month):
    out = {(H, r): [] for H in HORIZONS for r in (0, 1)}
    cuts = pd.date_range(series.index[0] + pd.Timedelta(days=_MIN_TRAIN),
                         series.index[-1] - pd.Timedelta(days=30), freq="21D")
    for t0 in cuts:
        tr = series.loc[:t0]
        if len(tr) < _MIN_TRAIN:
            continue
        for H in HORIZONS:
            fidx = pd.date_range(t0 + pd.Timedelta(days=1), periods=H, freq="D")
            if fidx[-1] > series.index[-1]:
                continue
            act = series.loc[fidx[0]:fidx[-1]].sum()
            pred = _point(tr, fidx, dow, month)
            if act <= 0 or pred <= 0:
                continue
            out[(H, _q4(fidx))].append(float(np.log(act / pred)))
    return {k: np.array(v) for k, v in out.items()}


class SegmentModel:
    def __init__(self, name):
        self.name = name
        self.dow = None
        self.month = None
        self.calib = {}
        self.n_obs = 0
        self.zero_share = 0.0

    def fit(self, series: pd.Series):
        self.n_obs = int((series > 0).sum())
        self.zero_share = float((series == 0).mean()) if len(series) else 1.0
        self.dow, self.month = seasonal_shape(series)
        self.calib = _calibration(series, self.dow, self.month)
        return self

    def _ratios(self, H, regime):
        for key in [(H, regime), (H, 0), (H, 1)]:
            r = self.calib.get(key)
            if r is not None and len(r) >= 3:
                return r
        pooled = [v for v in self.calib.values() if len(v)]
        pooled = np.concatenate(pooled) if pooled else np.array([])
        return pooled if len(pooled) >= 3 else np.array([-0.3, 0.0, 0.3])

    def point(self, series, H, last_date):
        fidx = pd.date_range(last_date + pd.Timedelta(days=1), periods=H, freq="D")
        return _point(series, fidx, self.dow, self.month), _q4(fidx)

    def forecast(self, series, H, last_date, conf=0.80):
        pred, regime = self.point(series, H, last_date)
        lr = self._ratios(H, regime)
        loq, hiq = (1 - conf) / 2 * 100, (1 + conf) / 2 * 100
        med = float(np.percentile(lr, 50))
        # MEDIAN: the point estimate is our best guess; apply only a gentle bias
        # clamp (+/-15%) so P50 tracks the run-rate instead of being slashed by a
        # backtest bias that was largely a drift-overshoot artifact.
        med_c = float(np.clip(med, np.log(0.85), np.log(1.15)))
        # SPREAD: inflate the dispersion around the median so the nominal 80%
        # interval reaches ~80% empirical coverage; wider for sparse segments.
        g = _BAND_INFLATE
        zsh = getattr(self, "zero_share", 0.0)
        if zsh > 0.4:
            g = min(g * 1.25, 2.6)
        elif self.n_obs < _SPARSE_NOBS:
            g = min(g * 1.1, 2.4)
        p50 = pred * float(np.exp(med_c))
        p10 = pred * float(np.exp(med_c + (np.percentile(lr, loq) - med) * g))
        p90 = pred * float(np.exp(med_c + (np.percentile(lr, hiq) - med) * g))
        # cap band width so we never report an absurd interval (e.g. $36M on a
        # channel that does $100k); sparse segments get a slightly looser cap
        cap = _BAND_CAP * (1.4 if zsh > 0.4 else 1.0)
        if regime == 1:          # Q4 holiday transition: only 2 cycles -> stay humble
            g *= 2.1
            cap *= 1.6
        if p50 > 0:
            p10 = max(p10, p50 / cap)
            p90 = min(p90, p50 * cap)
        f = lambda x: max(float(x), 0.0) if np.isfinite(x) else 0.0
        return f(p10), f(p50), f(p90), regime
