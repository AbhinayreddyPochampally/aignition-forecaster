import numpy as np, pandas as pd
from harness import print_summary
def seasonal_naive(train, H):
    # forecast = sum of the same H-day window one year earlier; band from yearly ratios
    end = train.index[-1]
    ly0 = end - pd.Timedelta(days=365) + pd.Timedelta(days=1)
    ly1 = ly0 + pd.Timedelta(days=H-1)
    seg = train.loc[ly0:ly1]
    base = float(seg.sum()) if len(seg) else float(train.tail(H).sum())
    if base <= 0: base = float(train.tail(H).sum())
    return base*0.5, base, base*1.8
if __name__ == "__main__":
    print_summary(seasonal_naive, label="seasonal-naive (last year)")
