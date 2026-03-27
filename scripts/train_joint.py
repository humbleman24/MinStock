#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import numpy as np
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from scipy.stats import pearsonr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from minmodel.data.joint_market import JointSequenceDataset
from minmodel.models.ts2vec import TS2Vec
from minmodel.models.transformer_predictor import TransformerPredictor
from minmodel.models.joint_predictor import JointTrendPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-End Joint Train (TS2Vec + Transformer).")
    parser.add_argument("--data-dir", default="data/raw/baostock_5m")
    parser.add_argument("--ts2vec-ckpt", default="artifacts/ts2vec_cs_cache_e50_lr1e-3.pt")
    parser.add_argument("--sequence-length", type=int, default=5, help="Number of days (D).")
    parser.add_argument("--future-horizon", type=int, default=1, help="Predict N days ahead.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--pooling-type", type=str, default="last", choices=["last", "mean", "max", "attention"])
    parser.add_argument("--unfreeze-ts2vec", action="store_true")
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train/Test split ratio.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-path", default="artifacts/joint_predictor.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    print(f"Loading data from {args.data_dir}...")
    dataset = JointSequenceDataset(
        raw_data_dir=args.data_dir,
        sequence_length=args.sequence_length,
        future_horizon=args.future_horizon,
        max_files=args.max_files
    )
    if len(dataset) == 0:
        raise RuntimeError("No valid samples found. Check raw data.")
    
    train_size = int(len(dataset) * args.train_ratio)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    print(f"Dataset split: {train_size} train, {val_size} validation samples.")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print("Initializing models...")
    ts2vec_model = TS2Vec(input_dim=6, hidden_dim=64, output_dim=128, depth=6)
    if Path(args.ts2vec_ckpt).exists():
        ckpt = torch.load(args.ts2vec_ckpt, map_location="cpu")
        if "model" in ckpt:
            ckpt = ckpt["model"]
        ts2vec_model.load_state_dict(ckpt, strict=False)
    
    transformer_model = TransformerPredictor(
        input_dim=128, d_model=128, nhead=4, num_layers=3, output_dim=1
    )
    
    model = JointTrendPredictor(
        ts2vec_model=ts2vec_model,
        transformer_predictor=transformer_model,
        pooling_type=args.pooling_type,
        freeze_ts2vec=not args.unfreeze_ts2vec
    ).to(args.device)
    
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    criterion = torch.nn.MSELoss()

    best_val_ic = -1.0

    print(f"Starting training on {args.device}...")
    for epoch in range(1, args.epochs + 1):
        # ---------------- TRAIN ----------------
        model.train()
        total_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [Train]")
        for features, labels in pbar:
            features = features.to(args.device)
            labels = labels.to(args.device).unsqueeze(-1)
            
            optimizer.zero_grad()
            preds = model(features)
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        train_loss = total_loss / len(train_loader)
        
        # ---------------- VALIDATION ----------------
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for features, labels in val_loader:
                features = features.to(args.device)
                labels = labels.to(args.device).unsqueeze(-1)
                
                preds = model(features)
                loss = criterion(preds, labels)
                val_loss += loss.item()
                
                all_preds.extend(preds.squeeze(-1).cpu().numpy())
                all_labels.extend(labels.squeeze(-1).cpu().numpy())
                
        val_loss /= len(val_loader)
        
        # Calculate Information Coefficient (IC) and Rank IC (Spearman)
        preds_np = np.array(all_preds)
        labels_np = np.array(all_labels)
        
        if len(preds_np) > 1 and np.std(preds_np) > 1e-6 and np.std(labels_np) > 1e-6:
            ic_val, _ = pearsonr(preds_np, labels_np)
            # MSE, IC, Directional Accuracy (Rank)
            # 计算简单的方向准确率 (>0 视为涨)
            acc = np.mean((preds_np > 0) == (labels_np > 0)) * 100
        else:
            ic_val = 0.0
            acc = 0.0
            
        print(f"Epoch {epoch} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | Val IC: {ic_val:.4f} | Acc: {acc:.2f}%")
        
        # Save best model
        if ic_val > best_val_ic:
            best_val_ic = ic_val
            save_path = Path(args.save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f" -> Best model saved with IC: {best_val_ic:.4f}")

if __name__ == "__main__":
    main()
