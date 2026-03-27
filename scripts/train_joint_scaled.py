#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path
import sys
import time

import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Subset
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
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--pooling-type", type=str, default="last", choices=["last", "mean", "max", "attention"])
    parser.add_argument("--unfreeze-ts2vec", action="store_true")
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train/Test split ratio.")
    parser.add_argument("--split-mode", type=str, default="fixed_date", choices=["fixed_date", "time", "random"])
    parser.add_argument("--split-date", type=str, default="", help="Dead split date, e.g. 2024-01-01")
    parser.add_argument("--embargo-days", type=int, default=0, help="Purge days around split boundary")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-path", default="artifacts/joint_predictor_scaled.pt")
    return parser.parse_args()


def build_split_indices(
    dataset: JointSequenceDataset,
    train_ratio: float,
    split_mode: str,
    seed: int,
    split_date: str,
    embargo_days: int,
) -> tuple[list[int], list[int]]:
    n = len(dataset)
    if n == 0:
        return [], []

    if getattr(dataset, "_is_cached_npz", False):
        end_dates = np.asarray(dataset.dates).astype(str)
        target_dates = np.asarray(dataset.targets).astype(str)
    else:
        end_dates = np.array([dataset.get_date(i) for i in range(n)], dtype=str)
        target_dates = np.array([dataset.get_target_date(i) for i in range(n)], dtype=str)

    if split_mode == "random":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        cut = int(n * train_ratio)
        return perm[:cut].tolist(), perm[cut:].tolist()

    if split_mode == "fixed_date":
        if not split_date:
            raise ValueError("split_mode=fixed_date requires --split-date YYYY-MM-DD")
        split_day = pd.to_datetime(split_date, errors="raise").date()
        embargo = timedelta(days=max(int(embargo_days), 0))
        train_cutoff = split_day - embargo
        val_start = split_day + embargo

        train_cutoff_s = train_cutoff.isoformat()
        val_start_s = val_start.isoformat()
        valid_mask = (
            (np.char.str_len(end_dates) >= 10)
            & (np.char.str_len(target_dates) >= 10)
            & (np.char.find(end_dates, "-") >= 0)
            & (np.char.find(target_dates, "-") >= 0)
        )
        train_mask = valid_mask & (target_dates <= train_cutoff_s)
        val_mask = valid_mask & (end_dates > val_start_s)
        train_indices = np.nonzero(train_mask)[0].tolist()
        val_indices = np.nonzero(val_mask)[0].tolist()
        purged = n - len(train_indices) - len(val_indices)

        print(
            f"[Fixed Split] split_date={split_day} embargo_days={embargo_days} "
            f"train_target<={train_cutoff} val_end>{val_start} purged={purged}"
        )
        return train_indices, val_indices

    # Global OOT (Out-Of-Time) split based on absolute calendar dates
    sorted_dates = np.sort(np.unique(target_dates))
    cut_idx = int(len(sorted_dates) * train_ratio)
    
    if cut_idx == 0 or cut_idx == len(sorted_dates):
        print("[WARN] Ratio makes cut at the boundary. Falling back to simple index split.")
        cut = int(n * train_ratio)
        return list(range(cut)), list(range(cut, n))
        
    cutoff_date = sorted_dates[cut_idx]
    print(f"[OOT Split] Dates before '{cutoff_date}' -> Train, '{cutoff_date}' onwards -> Validation.")

    train_indices = np.nonzero(target_dates < cutoff_date)[0].tolist()
    val_indices = np.nonzero(target_dates >= cutoff_date)[0].tolist()

    return train_indices, val_indices


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    print(f"Loading data from {args.data_dir}...")
    t0 = time.time()
    dataset = JointSequenceDataset(
        raw_data_dir=args.data_dir,
        sequence_length=args.sequence_length,
        future_horizon=args.future_horizon,
        max_files=args.max_files,
        cache_dir="data/processed/joint_cache"
    )
    print(f"[Timing] Dataset init took {time.time() - t0:.2f}s")
    if len(dataset) == 0:
        raise RuntimeError("No valid samples found. Check raw data.")
    
    # --- IMPORTANT: SCALE LABELS BY 100 IN MEMORY ---
    dataset.scale_labels_inplace(100.0)
    # ------------------------------------------------
    
    t1 = time.time()
    train_indices, val_indices = build_split_indices(
        dataset=dataset,
        train_ratio=args.train_ratio,
        split_mode=args.split_mode,
        seed=args.seed,
        split_date=args.split_date,
        embargo_days=args.embargo_days,
    )
    print(f"[Timing] Split build took {time.time() - t1:.2f}s")
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    
    train_size = len(train_indices)
    val_size = len(val_indices)
    print(f"Dataset split ({args.split_mode}): {train_size} train, {val_size} validation samples (Labels x100).")
    pin_memory = args.device.startswith("cuda")
    loader_kwargs: dict[str, object] = {
        "num_workers": max(int(args.num_workers), 0),
        "pin_memory": pin_memory,
    }
    if loader_kwargs["num_workers"] > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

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
    # Using L1Loss instead of MSELoss for stable gradients on finance data
    criterion = torch.nn.L1Loss()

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
            
            # Add Gradient Clipping to prevent explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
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
        
        preds_np = np.array(all_preds)
        labels_np = np.array(all_labels)
        
        # Prevent division by zero if model collapses to predicting constant values
        pred_std = np.std(preds_np)
        if len(preds_np) > 1 and pred_std > 1e-6 and np.std(labels_np) > 1e-6:
            ic_val, _ = pearsonr(preds_np, labels_np)
            acc = np.mean((preds_np > 0) == (labels_np > 0)) * 100
        else:
            ic_val = 0.0
            acc = 0.0

        daily_ic = 0.0
        if len(val_indices) == len(preds_np):
            day_to_pred_label: dict[str, list[tuple[float, float]]] = {}
            for i, ds_idx in enumerate(val_indices):
                day = dataset.get_target_date(ds_idx)
                if day:
                    day_to_pred_label.setdefault(day, []).append((float(preds_np[i]), float(labels_np[i])))
            day_ics: list[float] = []
            for pairs in day_to_pred_label.values():
                if len(pairs) < 2:
                    continue
                p = np.array([x for x, _ in pairs], dtype=float)
                y = np.array([y for _, y in pairs], dtype=float)
                if np.std(p) <= 1e-6 or np.std(y) <= 1e-6:
                    continue
                one_day_ic, _ = pearsonr(p, y)
                if np.isfinite(one_day_ic):
                    day_ics.append(float(one_day_ic))
            if day_ics:
                daily_ic = float(np.mean(day_ics))
            
        print(
            f"Epoch {epoch} | Train Loss: {train_loss:.6f} | Val L1 Loss: {val_loss:.6f} | "
            f"Val IC: {ic_val:.4f} | Daily IC: {daily_ic:.4f} | Acc: {acc:.2f}% | Pred_Std: {pred_std:.6f}"
        )
        
        if ic_val > best_val_ic and acc > 50.0:
            best_val_ic = ic_val
            save_path = Path(args.save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f" -> Best model saved with IC: {best_val_ic:.4f}")

if __name__ == "__main__":
    main()
