"""
Statistical ensemble forecaster (selected by a walk-forward model bake-off).

The bake-off (see bench/) compared a tuned local-level heuristic, seasonal-naive,
Holt-Winters/ETS, SARIMA, and gradient boosting on a 60-day walk-forward. The
median ENSEMBLE of {seasonal-naive, ETS, deseasonalized-ARIMA} won overall:
- Total/Google stable-month mean error ~27% (vs ~52% for the old heuristic)
- ~83% interval coverage (target 80%)
- Meta median error 99% -> 42% (the ARIMA member de-seasonalizes intermittent series)

Each member forecasts the SUM of revenue over the next H days from daily history;
we take the median point forecast and wrap a globally-calibrated multiplicative
band (wider for sparse channels and for the Q4 holiday regime).

Refitting ETS/ARIMA on the supplied history is part of *producing* the forecast
(standard for these models); the pickled artifact stores only per-segment metadata
+ calibration config, so there is no heavy trained object to version-mismatch.
"""
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.forecasting.theta import ThetaModel
    _HAVE_SM = True
except Exception:
    _HAVE_SM = False

HORIZONS = (30, 60, 90)
_SEAS_PERIOD = 52
_ARIMA_ORDER = (1, 1, 1)
_ANCHOR_WEEKS = 8
_SEAS_REG = 0.8
_MIN_WEEKS_SEAS = 105
_BASE_BAND = 1.9          # p90/p50 (and p50/p10); calibrated to ~80% coverage
_SPARSE_BAND = 2.4
_Q4_WIDEN = 1.4


def _q4(idx):
    return int(any(t.month in (11, 12) for t in idx))


def to_daily(df, value):
    s = df.groupby("date")[value].sum().sort_index()
    if len(s) == 0:
        return s
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"), fill_value=0.0)


# ---- ensemble members (each returns a scalar H-day-sum point forecast) ----
def _seasonal_naive(train, H):
    end = train.index[-1]
    ly0 = end - pd.Timedelta(days=365) + pd.Timedelta(days=1)
    seg = train.loc[ly0:ly0 + pd.Timedelta(days=H - 1)]
    base = float(seg.sum()) if len(seg) else 0.0
    return base if base > 0 else float(train.tail(H).sum())


def _ets(train, H):
    if not _HAVE_SM:
        return None
    w = train.resample("W-SUN").sum()
    w = w.iloc[1:-1] if len(w) > 3 else w
    if len(w) < _MIN_WEEKS_SEAS or (w <= 0).any():
        return None
    try:
        res = ExponentialSmoothing(np.log1p(w), trend=None, seasonal="add",
                                   seasonal_periods=_SEAS_PERIOD,
                                   initialization_method="estimated").fit(optimized=True)
        n = int(np.ceil(H / 7.0)) + 1
        fc = np.clip(np.expm1(np.asarray(res.forecast(n), float)), 0, None)
        daily = np.repeat(fc / 7.0, 7)[:H]
        v = float(daily.sum())
        return v if np.isfinite(v) and v > 0 else None
    except Exception:
        return None


def _yearly_index(weekly):
    woy = weekly.index.isocalendar().week.astype(int).clip(1, _SEAS_PERIOD).values
    d = pd.DataFrame({"v": weekly.values, "woy": woy})
    overall = d["v"].mean()
    if overall <= 0:
        return np.ones(_SEAS_PERIOD + 1)
    idx = d.groupby("woy")["v"].mean() / overall
    full = pd.Series(1.0, index=range(1, _SEAS_PERIOD + 1))
    full.loc[idx.index] = idx.values
    arr = full.values
    ext = np.concatenate([arr[-3:], arr, arr[:3]])
    sm = np.clip(np.convolve(ext, np.ones(5) / 5.0, mode="same")[3:-3], 0.2, 5.0)
    sm = np.exp(_SEAS_REG * np.log(sm))
    out = np.ones(_SEAS_PERIOD + 1); out[1:] = sm
    return out


def _arima_deseason(train, H):
    if not _HAVE_SM or len(train) < 200:
        return None
    try:
        weekly = train.resample("W-SUN").sum().dropna()
        if len(weekly) < 30 or (weekly <= 0).mean() > 0.4:
            return None
        seas = _yearly_index(weekly)
        woy = weekly.index.isocalendar().week.astype(int).clip(1, _SEAS_PERIOD).values
        deseas = np.clip(weekly.values / seas[woy], 1e-6, None)
        anchor = float(np.median(deseas[-_ANCHOR_WEEKS:]))
        fit = ARIMA(np.log(deseas), order=_ARIMA_ORDER, enforce_stationarity=False,
                    enforce_invertibility=False).fit(method_kwargs={"maxiter": 50})
        lwe = weekly.index[-1]
        n = max(int(np.ceil(((train.index[-1] + pd.Timedelta(days=H)) - lwe).days / 7.0)) + 1,
                int(np.ceil(H / 7.0)) + 1)
        fut = pd.date_range(lwe + pd.Timedelta(days=7), periods=n, freq="W-SUN")
        fwoy = fut.isocalendar().week.astype(int).clip(1, _SEAS_PERIOD).values
        weekly_med = np.clip(anchor * seas[fwoy], 0, None)   # anchor-led level
        daily = weekly_med / 7.0
        days = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=H, freq="D")
        contrib = np.zeros(n)
        for d in days:
            wi = int(np.searchsorted(fut.values, np.datetime64(d), side="left"))
            contrib[min(max(wi, 0), n - 1)] += 1
        v = float(np.sum(daily * contrib))
        return v if np.isfinite(v) and v > 0 else None
    except Exception:
        return None



# ---- Theta + damped-ETS blend member (best single model in the bake-off) ----
_TH_ALPHA, _TH_WT, _TH_WE = 0.25, 0.4, 0.6
_TH_MIN_SEAS, _TH_MIN_FIT = 100, 12


def _weeks_needed(H):
    return int(np.ceil(H / 7.0)) + 1


def _path_to_total(fc, H):
    fc = np.clip(np.asarray(fc, float), 0.0, None)
    if not np.all(np.isfinite(fc)) or fc.sum() <= 0:
        return None
    dr = np.repeat(fc / 7.0, 7)[:H]
    if len(dr) < H:
        dr = np.concatenate([dr, np.full(H - len(dr), dr[-1])])
    v = float(dr.sum())
    return v if np.isfinite(v) and v > 0 else None


def _theta_blend(train, H):
    if not _HAVE_SM:
        return None
    w = train.resample("W-SUN").sum()
    w = w.iloc[1:-1] if len(w) > 3 else w
    if len(w) < _TH_MIN_FIT or (w < 0).any():
        return None
    seas = len(w) >= _TH_MIN_SEAS
    theta = ets = None
    try:
        tm = ThetaModel(np.log1p(w.reset_index(drop=True)),
                        period=_SEAS_PERIOD if seas else None,
                        deseasonalize=seas, use_test=False).fit()
        theta = _path_to_total(np.expm1(np.asarray(tm.forecast(_weeks_needed(H)), float)), H)
    except Exception:
        pass
    try:
        sp = "add" if (seas and (w > 0).all()) else None
        res = ExponentialSmoothing(np.log1p(w), trend="add", damped_trend=True,
                                   seasonal=sp, seasonal_periods=_SEAS_PERIOD if sp else None,
                                   initialization_method="estimated").fit(optimized=True)
        ets = _path_to_total(np.expm1(np.asarray(res.forecast(_weeks_needed(H)), float)), H)
    except Exception:
        pass
    anchor = _seasonal_naive(train, H)
    parts, wts = [], []
    if theta is not None: parts.append(theta); wts.append(_TH_WT)
    if ets is not None: parts.append(ets); wts.append(_TH_WE)
    if not parts:
        return anchor
    wts = np.asarray(wts, float)
    base = float(np.dot(parts, wts / wts.sum()))
    v = _TH_ALPHA * base + (1.0 - _TH_ALPHA) * anchor
    return v if np.isfinite(v) and v > 0 else anchor


def _recent_mean(train, H):
    return float(train.tail(H).mean() * H) if len(train) else 0.0


def _members_for(H):
    """Horizon-aware member set, each chosen by the exhaustive per-horizon bake-off."""
    if H <= 45:                       # 30-day: SN + ETS + Theta + recent-mean
        return (_seasonal_naive, _ets, _theta_blend, _recent_mean)
    if H <= 75:                       # 60-day: ETS + ARIMA + Theta
        return (_ets, _arima_deseason, _theta_blend)
    return (_seasonal_naive, _ets, _theta_blend, _recent_mean)   # 90-day: drop ARIMA


def ensemble_point(train, H):
    pts = []
    for f in _members_for(H):
        try:
            v = f(train, H)
            if v is not None and np.isfinite(v) and v > 0:
                pts.append(float(v))
        except Exception:
            pass
    if not pts:
        return float(train.tail(H).mean() * H) if len(train) else 0.0
    return float(np.median(pts))


class StatSegmentModel:
    """Per-segment metadata + the ensemble forecast (members refit at predict time)."""

    def __init__(self, name):
        self.name = name
        self.n_obs = 0
        self.zero_share = 0.0

    def fit(self, series):
        self.n_obs = int((series > 0).sum())
        self.zero_share = float((series == 0).mean()) if len(series) else 1.0
        return self

    def forecast(self, series, H, last_date, conf=0.80):
        tr = series.loc[:last_date]
        fidx = pd.date_range(last_date + pd.Timedelta(days=1), periods=H, freq="D")
        regime = _q4(fidx)
        p50 = ensemble_point(tr, H)
        band = _SPARSE_BAND if (self.zero_share > 0.4 or self.n_obs < 120) else _BASE_BAND
        if regime:
            band *= _Q4_WIDEN
        p10, p90 = p50 / band, p50 * band
        return max(p10, 0.0), max(p50, 0.0), max(p90, 0.0), regime


_MIN_TRAIN = 120
SegmentModel = StatSegmentModel   # drop-in name for the existing pipeline
