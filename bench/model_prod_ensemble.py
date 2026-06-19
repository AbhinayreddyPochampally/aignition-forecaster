import sys, os
sys.path.insert(0, os.path.join("..","src"))
import forecast_stat as fs
from harness import print_summary
def prod(train,H):
    p50=fs.ensemble_point(train,H)
    band=1.9
    return p50/band,p50,p50*band
if __name__=="__main__": print_summary(prod, label="PROD ensemble (src/forecast_stat)")
