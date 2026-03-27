import torch
import numpy as np
from src.minmodel.data.joint_market import JointSequenceDataset

ds = JointSequenceDataset(raw_data_dir="data/raw/baostock_5m", max_files=10)
y_all = [ds[i][1].item() for i in range(len(ds))]

print(f"Num samples: {len(y_all)}")
if len(y_all) > 0:
    print(f"Mean return: {np.mean(y_all):.6f}")
    print(f"Std return: {np.std(y_all):.6f}")
    print(f"Min return: {np.min(y_all):.6f}, Max return: {np.max(y_all):.6f}")
