import sys, os; sys.path.insert(0, os.path.join("..","src"))
import numpy as np, pandas as pd
import forecast_stat as fs
from harness import print_summary, evaluate
# import theta point fn
import importlib.util
spec=importlib.util.spec_from_file_location("mt","model_theta.py"); mt=importlib.util.module_from_spec(spec); spec.loader.exec_module(mt)
# find theta callable
theta_fn=getattr(mt,"theta_model",None) or getattr(mt,"theta",None)
def ens4(train,H):
    pts=[]
    for f in (fs._seasonal_naive, fs._ets, fs._arima_deseason):
        try:
            v=f(train,H)
            if v and np.isfinite(v) and v>0: pts.append(float(v))
        except: pass
    try:
        _,tp,_=theta_fn(train,H)
        if np.isfinite(tp) and tp>0: pts.append(float(tp))
    except: pass
    if not pts: return (float(train.tail(H).mean()*H),)*3
    p50=float(np.median(pts)); band=1.9
    return p50/band,p50,p50*band
if __name__=="__main__":
    print_summary(ens4, label="4-model ensemble (+Theta)", names=("TOTAL","Google","Meta","Bing"))
