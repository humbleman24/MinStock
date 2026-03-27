import torch
import numpy as np
import time
from pathlib import Path
from tqdm import tqdm

def main():
    old_file = Path("data/processed/joint_cache/joint_dataset_v3_baostock_5m_qfq_len5_hz1_max0.pt")
    new_file = Path("data/processed/joint_cache/joint_dataset_v4_baostock_5m_qfq_len5_hz1_max0.npz")
    
    if not old_file.exists():
        print(f"File {old_file} not found!")
        return

    print("Loading slow List[Dict] cache... (Grab a coffee, this will take 3-5 mins one last time)")
    s_time = time.time()
    data = torch.load(old_file)
    print(f"Loaded {len(data)} samples in {time.time() - s_time:.2f} seconds.")

    print("Re-packing into continuous arrays (SoA structure)...")
    xs = []
    ys = []
    codes = []
    window_idxs = []
    dates = []
    target_dates = []

    for d in tqdm(data):
        xs.append(d['x'].numpy())  # Convert to numpy for fast storage
        ys.append(d['y'].numpy())
        codes.append(d['code'])
        window_idxs.append(d['window_idx'])
        dates.append(d.get('date', d['target_date']))
        target_dates.append(d['target_date'])

    print("Stacking arrays...")
    X_arr = np.stack(xs)
    Y_arr = np.array(ys, dtype=np.float32)
    codes_arr = np.array(codes, dtype=str)
    window_idxs_arr = np.array(window_idxs, dtype=np.int32)
    dates_arr = np.array(dates, dtype=str)
    target_dates_arr = np.array(target_dates, dtype=str)

    print(f"Saving to extremely fast NPZ format: {new_file} ...")
    np.savez_compressed(
        new_file,
        X=X_arr,
        Y=Y_arr,
        codes=codes_arr,
        window_idxs=window_idxs_arr,
        dates=dates_arr,
        target_dates=target_dates_arr
    )
    print("Done! Future loads will be instantaneous.")

if __name__ == "__main__":
    main()
