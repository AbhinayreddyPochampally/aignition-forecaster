"""Exhaustive bake-off: every base model, every ensemble combination, multiple
aggregations. Caches each base model's per-window forecast, then evaluates all
2^k subsets cheaply. SCORE = Total+Google stable mean abs % error (lower better)."""
import sys, os, itertools, warnings
sys.path.insert(0, os.path.join("..","src"))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import ingest, forecast_stat as fs

DF = ingest.load_normalized(os.path.join("..","data"))
def series(name):
    sub = DF if name=="TOTAL" else DF[DF.channel==name]
    s = sub.groupby("date")["revenue"].sum().sort_index()
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"), fill_value=0.0)
def q4(idx): return any(t.month in (11,12) for t in idx)

# base models (point forecast of H-day sum)
BASE = {
    "SN":    fs._seasonal_naive,
    "ETS":   fs._ets,
    "ARIMA": fs._arima_deseason,
    "THETA": fs._theta_blend,
}
def recent_mean(train,H): return float(train.tail(H).mean()*H)
BASE["RMEAN"]=recent_mean

H=60; BAND=1.9; SEGS=["TOTAL","Google","Meta","Bing"]
# cache: per segment, list of (cut_pts dict, actual, q4)
cache={}
for name in SEGS:
    s=series(name); cuts=pd.date_range(s.index[0]+pd.Timedelta(days=200), s.index[-1]-pd.Timedelta(days=H), freq="14D")
    recs=[]
    for t0 in cuts:
        tr=s.loc[:t0]; fi=pd.date_range(t0+pd.Timedelta(days=1),periods=H,freq="D")
        if fi[-1]>s.index[-1]: continue
        act=float(s.loc[fi[0]:fi[-1]].sum())
        if act<=0: continue
        pts={}
        for k,f in BASE.items():
            try:
                v=f(tr,H); pts[k]=float(v) if (v and np.isfinite(v) and v>0) else np.nan
            except Exception: pts[k]=np.nan
        recs.append((pts,act,q4(fi)))
    cache[name]=recs

def score_combo(keys, agg="median"):
    out={}
    for name in SEGS:
        es=[]; q=[]
        for pts,act,isq in cache[name]:
            vals=[pts[k] for k in keys if np.isfinite(pts.get(k,np.nan))]
            if not vals: continue
            p50=float(np.median(vals) if agg=="median" else np.mean(vals))
            if p50<=0: continue
            err=abs(p50-act)/act*100; inb=int(p50/BAND<=act<=p50*BAND)
            (q if isq else es).append((err,inb))
        out[name]=dict(
            st_mean=float(np.mean([e for e,i in es])) if es else np.nan,
            st_med=float(np.median([e for e,i in es])) if es else np.nan,
            st_cov=100*np.mean([i for e,i in es]) if es else np.nan,
            q4_cov=100*np.mean([i for e,i in q]) if q else np.nan)
    sc=np.nanmean([out["TOTAL"]["st_mean"], out["Google"]["st_mean"]])
    cov=np.nanmean([out["TOTAL"]["st_cov"], out["Google"]["st_cov"]])
    return sc, cov, out["Meta"]["st_med"], out

keys=list(BASE.keys())
results=[]
for r in range(1,len(keys)+1):
    for combo in itertools.combinations(keys,r):
        for agg in (["median"] if r>2 else ["median","mean"]):
            sc,cov,meta,_=score_combo(combo,agg)
            results.append((sc,cov,meta,"+".join(combo),agg))
results.sort(key=lambda x:x[0])
print(f"{'SCORE':>6}{'cov':>5}{'Meta_med':>9}  combo (agg)")
for sc,cov,meta,combo,agg in results[:15]:
    print(f"{sc:5.1f}%{cov:4.0f}%{meta:8.0f}%  {combo} ({agg})")
print("\n... worst few ...")
for sc,cov,meta,combo,agg in results[-3:]:
    print(f"{sc:5.1f}%{cov:4.0f}%{meta:8.0f}%  {combo} ({agg})")
print(f"\nTotal combinations evaluated: {len(results)}")
