"""
Shared walk-forward benchmark harness for the model bake-off.

A candidate model is a function:
    model_fn(train: pd.Series, H: int) -> (p10, p50, p90)
returning the probabilistic forecast of the SUM of revenue over the next H days,
given a daily history `train` (a pandas Series indexed by day, gap-filled).

Use:
    from harness import series, evaluate, print_summary
    print_summary(my_model_fn, H=60)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd
import ingest

_DF = None
def _df():
    global _DF
    if _DF is None:
        _DF = ingest.load_normalized(os.path.join(os.path.dirname(__file__), "..", "data"))
    return _DF

def series(name):
    """name in {'TOTAL','Google','Meta','Bing'} -> gap-filled daily revenue Series."""
    d = _df()
    sub = d if name == "TOTAL" else d[d.channel == name]
    s = sub.groupby("date")["revenue"].sum().sort_index()
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"), fill_value=0.0)

def _q4(idx):
    return any(t.month in (11, 12) for t in idx)

def evaluate(model_fn, names=("TOTAL","Google","Meta"), H=60, step=14, min_train=200, conf=0.80):
    """Walk-forward. Returns per-segment dict with stable/q4 error + coverage."""
    res = {}
    for name in names:
        s = series(name)
        cuts = pd.date_range(s.index[0] + pd.Timedelta(days=min_train),
                             s.index[-1] - pd.Timedelta(days=H), freq=f"{step}D")
        rows = []
        for t0 in cuts:
            tr = s.loc[:t0]
            if len(tr) < min_train:
                continue
            fi = pd.date_range(t0 + pd.Timedelta(days=1), periods=H, freq="D")
            if fi[-1] > s.index[-1]:
                continue
            act = float(s.loc[fi[0]:fi[-1]].sum())
            if act <= 0:
                continue
            try:
                p10, p50, p90 = model_fn(tr, H)
            except Exception as e:
                rows.append((np.nan, 0, _q4(fi)))   # model failed this window
                continue
            err = abs(p50 - act) / act * 100
            inb = int(min(p10, p90) <= act <= max(p10, p90))
            rows.append((err, inb, _q4(fi)))
        st = [(e, i) for e, i, q in rows if not q and np.isfinite(e)]
        q4 = [(e, i) for e, i, q in rows if q and np.isfinite(e)]
        fails = sum(1 for e, i, q in rows if not np.isfinite(e))
        res[name] = {
            "stable_med": float(np.median([e for e, i in st])) if st else float("nan"),
            "stable_mean": float(np.mean([e for e, i in st])) if st else float("nan"),
            "stable_cov": 100 * np.mean([i for e, i in st]) if st else float("nan"),
            "stable_n": len(st),
            "q4_med": float(np.median([e for e, i in q4])) if q4 else float("nan"),
            "q4_cov": 100 * np.mean([i for e, i in q4]) if q4 else float("nan"),
            "fails": fails,
        }
    return res

def print_summary(model_fn, label="model", **kw):
    res = evaluate(model_fn, **kw)
    print(f"\n=== {label} (60-day walk-forward) ===")
    print(f"{'seg':8}{'stable_med':>11}{'stable_mean':>12}{'stable_cov':>11}{'q4_med':>8}{'q4_cov':>8}{'fails':>7}")
    for name, m in res.items():
        print(f"{name:8}{m['stable_med']:>10.0f}%{m['stable_mean']:>11.0f}%{m['stable_cov']:>10.0f}%"
              f"{m['q4_med']:>7.0f}%{m['q4_cov']:>7.0f}%{m['fails']:>7}")
    # headline score = mean of Total+Google stable mean-error (lower better)
    key = [res[n]["stable_mean"] for n in ("TOTAL","Google") if n in res]
    score = float(np.nanmean(key)) if key else float("nan")
    print(f"SCORE (Total+Google stable mean-err, lower=better): {score:.1f}%")
    return res
