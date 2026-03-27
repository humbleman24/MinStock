import multiprocessing
import time
from minmodel.data.joint_market import _parse_single_csv

def test():
    args = (Path("data/raw/baostock_5m/sh_600000_5m.csv"), 48, 5, 1, None)
    t0 = time.time()
    res = _parse_single_csv(args)
    print(f"Time: {time.time()-t0:.3f}s, Samples: {len(res)}")
    
if __name__ == "__main__":
    from pathlib import Path
    test()
