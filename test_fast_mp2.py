import concurrent.futures
import time
from minmodel.data.joint_market import _parse_single_csv
from pathlib import Path

def test():
    paths = list(Path("data/raw/baostock_5m").glob("*.csv"))[:10]
    args = [(p, 48, 5, 1, None) for p in paths]
    t0 = time.time()
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(_parse_single_csv, args))
        
    print(f"Time for 10 files: {time.time()-t0:.3f}s")
    
if __name__ == "__main__":
    test()
