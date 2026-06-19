"""Randomized walk-forward check of the DEPLOYED ensemble (src/forecast_stat).
Samples random cut dates and forecasts the next H days, comparing to actuals.
Usage: python random_eval.py --H 60 --seed 1 --n 30
"""
import argparse, sys, os
sys.path.insert(0, os.path.join("..", "src"))
import numpy as np, pandas as pd
import ingest, forecast_stat as fs

def series(df, name):
    sub = df if name == "TOTAL" else df[df.channel == name]
    s = sub.groupby("date")["revenue"].sum().sort_index()
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"), fill_value=0.0)

def q4(idx): return any(t.month in (11, 12) for t in idx)

def run(H, seed, n, names):
    df = ingest.load_normalized(os.path.join("..", "data"))
    rng = np.random.default_rng(seed)
    out = {}
    for name in names:
        s = series(df, name)
        lo = s.index[0] + pd.Timedelta(days=200)
        hi = s.index[-1] - pd.Timedelta(days=H)
        valid = pd.date_range(lo, hi, freq="D")
        if len(valid) == 0:
            continue
        picks = rng.choice(len(valid), size=min(n, len(valid)), replace=False)
        cuts = [valid[i] for i in sorted(picks)]
        rows = []
        m = fs.StatSegmentModel(name).fit(s.loc[:cuts[-1]])  # metadata only
        for t0 in cuts:
            tr = s.loc[:t0]
            fi = pd.date_range(t0 + pd.Timedelta(days=1), periods=H, freq="D")
            act = float(s.loc[fi[0]:fi[-1]].sum())
            if act <= 0: continue
            p10, p50, p90, _ = m.forecast(tr, H, t0, 0.80)
            rows.append((abs(p50-act)/act*100, int(min(p10,p90)<=act<=max(p10,p90)), q4(fi)))
        st = [(e,i) for e,i,qq in rows if not qq]
        q = [(e,i) for e,i,qq in rows if qq]
        out[name] = dict(
            n=len(rows),
            st_med=float(np.median([e for e,i in st])) if st else float('nan'),
            st_mean=float(np.mean([e for e,i in st])) if st else float('nan'),
            st_cov=100*np.mean([i for e,i in st]) if st else float('nan'),
            q4_med=float(np.median([e for e,i in q])) if q else float('nan'),
            q4_cov=100*np.mean([i for e,i in q]) if q else float('nan'),
        )
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--segments", default="TOTAL,Google,Meta,Bing")
    a = ap.parse_args()
    res = run(a.H, a.seed, a.n, a.segments.split(","))
    print(f"=== H={a.H}d  seed={a.seed}  n={a.n} random cuts/segment ===")
    print(f"{'seg':8}{'st_med':>8}{'st_mean':>9}{'st_cov':>8}{'q4_med':>8}{'q4_cov':>8}{'N':>5}")
    for k,v in res.items():
        print(f"{k:8}{v['st_med']:>7.0f}%{v['st_mean']:>8.0f}%{v['st_cov']:>7.0f}%{v['q4_med']:>7.0f}%{v['q4_cov']:>7.0f}%{v['n']:>5}")
    key=[res[s]['st_mean'] for s in ('TOTAL','Google') if s in res]
    print(f"SCORE(Total+Google stable mean)={np.nanmean(key):.1f}%")
