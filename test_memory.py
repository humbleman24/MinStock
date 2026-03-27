from pathlib import Path
import torch

try:
    cache_file = Path("data/processed/joint_cache/joint_dataset_baostock_5m_qfq_len5_hz1_max0.pt")
    if cache_file.exists():
        data = torch.load(cache_file, map_location='cpu')
        print(f"Successfully loaded. Total Samples: {len(data)}")
    else:
        print("Cache file not found.")
except Exception as e:
    print(f"Error: {e}")
