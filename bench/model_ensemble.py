import numpy as np, pandas as pd
from harness import evaluate, print_summary
from model_seasonal_naive import seasonal_naive
from model_sarima import sarima
from model_ets import ets_model

MODELS=[seasonal_naive, sarima, ets_model]

def make_ensemble(band=1.9, agg="median"):
    def ens(train, H):
        p50s=[]
        for m in MODELS:
            try:
                _,p,_=m(train,H)
                if np.isfinite(p) and p>0: p50s.append(p)
            except Exception:
                pass
        if not p50s:
            b=float(train.tail(H).mean()*H); return b/band,b,b*band
        p50=float(np.median(p50s) if agg=="median" else np.mean(p50s))
        return p50/band, p50, p50*band
    return ens

if __name__=="__main__":
    best=None
    for agg in ["median","mean"]:
        for band in [1.7,1.9,2.1]:
            r=evaluate(make_ensemble(band,agg))
            sc=np.nanmean([r['TOTAL']['stable_mean'],r['Google']['stable_mean']])
            cov=np.nanmean([r['TOTAL']['stable_cov'],r['Google']['stable_cov']])
            mmed=r['Meta']['stable_med']
            print(f"agg={agg:6} band={band}: SCORE={sc:4.1f}% cov={cov:3.0f}%  Meta_med={mmed:.0f}%")
            if best is None or sc<best[0]: best=(sc,agg,band)
    print(f"\nBEST ensemble: SCORE={best[0]:.1f}% (agg={best[1]}, band={best[2]})")
    print_summary(make_ensemble(best[2],best[1]), label=f"ENSEMBLE {best[1]} band={best[2]}")
