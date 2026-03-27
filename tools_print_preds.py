import torch
import numpy as np
from src.minmodel.data.joint_market import JointSequenceDataset
from src.minmodel.models.ts2vec import TS2Vec
from src.minmodel.models.transformer_predictor import TransformerPredictor
from src.minmodel.models.joint_predictor import JointTrendPredictor

checkpoint = 'artifacts/joint_predictor_scaled.pt'

ds = JointSequenceDataset(raw_data_dir="data/raw/baostock_5m", max_files=50)

ts2vec_model = TS2Vec(input_dim=6, hidden_dim=64, output_dim=128, depth=6)
transformer_model = TransformerPredictor(input_dim=128, d_model=128, nhead=4, num_layers=3, output_dim=1)
model = JointTrendPredictor(ts2vec_model, transformer_model, pooling_type='attention')

try:
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
except Exception as e:
    print(f"Skipping checkpoint load (file missing or unmatched?): {e}")

model.eval()
with torch.no_grad():
    x, y = ds[0]
    out = model(x.unsqueeze(0))
    print(f"Sample 0 Pred: {out.item():.6f}, Label: {y.item() * 100:.6f} (scaled)")
    
    preds = []
    labels = []
    # Test batch of 16
    for i in range(16):
        if i >= len(ds): break
        x, y = ds[i]
        out = model(x.unsqueeze(0))
        preds.append(out.item())
        labels.append(y.item() * 100)
    
    print("\nBatch of 16 predictions vs labels:")
    print("Preds:", np.round(preds, 4))
    print("Labels:", np.round(labels, 4))
    print("Preds Std:", np.std(preds))
