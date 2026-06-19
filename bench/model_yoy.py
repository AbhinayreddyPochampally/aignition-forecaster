import numpy as np, pandas as pd
from harness import series, evaluate, print_summary

def make_yoy(RW=56, band=2.0, ratio_clip=(0.55,1.8)):
    def yoy(train, H):
        end=train.index[-1]
        # same H-day window one year ago
        ly0=end-pd.Timedelta(days=365)+pd.Timedelta(days=1); ly1=ly0+pd.Timedelta(days=H-1)
        ly_win=train.loc[ly0:ly1]
        base=float(ly_win.sum())
        if len(ly_win)<H*0.6 or base<=0:           # not enough last-year data -> recent mean
            base=float(train.tail(H).mean()*H); return base/band, base, base*band
        # recent YoY growth: this year's last RW days vs same RW days last year
        now=float(train.tail(RW).sum())
        ly_recent=train.loc[end-pd.Timedelta(days=365+RW-1):end-pd.Timedelta(days=365)]
        ratio=now/float(ly_recent.sum()) if float(ly_recent.sum())>0 else 1.0
        ratio=min(max(ratio,ratio_clip[0]),ratio_clip[1])
        p50=base*ratio
        return p50/band, p50, p50*band
    return yoy

if __name__=="__main__":
    best=None
    for RW in [42,56,84]:
        for band in [1.7,2.0,2.3]:
            r=evaluate(make_yoy(RW,band))
            score=np.nanmean([r['TOTAL']['stable_mean'],r['Google']['stable_mean']])
            cov=np.nanmean([r['TOTAL']['stable_cov'],r['Google']['stable_cov']])
            print(f"RW={RW} band={band}: SCORE={score:4.1f}%  cov={cov:3.0f}%  (T med {r['TOTAL']['stable_med']:.0f}% / G med {r['Google']['stable_med']:.0f}%)")
            if best is None or score<best[0]: best=(score,RW,band,cov)
    print(f"\nBEST: SCORE={best[0]:.1f}% at RW={best[1]} band={best[2]} cov={best[3]:.0f}%")
    print_summary(make_yoy(best[1],best[2]), label=f"YoY-scaled (RW={best[1]},band={best[2]})")
