#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import torch
from torch.utils.data import DataLoader
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# 导入我们刚刚写的 DataLoader
from minmodel.data.market_cross_sectional import (
    CrossSectionalDataset,
    CachedCrossSectionalDataset,
    cross_sectional_collate,
    cached_cross_sectional_collate,
)
from minmodel.models.ts2vec import TS2Vec

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain TS2Vec with Cross-Sectional Batches.")
    parser.add_argument("--data-dir", default="data/raw/baostock_5m_qfq")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--output-dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--temporal-unit", type=int, default=4, help="Controls temporal loss hierarchy level.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-path", default="artifacts/ts2vec_cross_sectional.pt")
    parser.add_argument("--cache-dir", default="", help="If provided, train from preprocessed cache directory.")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    
    if args.cache_dir:
        print(f"初始化 Cached CrossSectional Dataset: {args.cache_dir}")
        dataset = CachedCrossSectionalDataset(cache_dir=args.cache_dir)
        collate_fn = cached_cross_sectional_collate
    else:
        print("初始化 CrossSectional Dataset (此过程可能会花费几分钟扫描CSV)...")
        dataset = CrossSectionalDataset(raw_data_dir=args.data_dir, min_seq_len=48)
        collate_fn = cross_sectional_collate
    
    if len(dataset) == 0:
        raise RuntimeError("未找到包含足够K线长度的完整日期截面数据。")

    # 注意：这里的 batch_size 必须是 1，意思是每次抽 1 天。
    loader = DataLoader(
        dataset, 
        batch_size=1, 
        shuffle=True, 
        collate_fn=collate_fn
    )

    model = TS2Vec(
        input_dim=6, # open, high, low, close, volume, amount
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        depth=args.depth,
        causal=True  # 我们开启因果防止未来数据泄露
    ).to(args.device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(f"开始训练，总天数(迭代次数): {len(dataset)} | Temporal Unit={args.temporal_unit}")
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        valid_batches = 0

        epoch_iter = loader
        if tqdm is not None:
            epoch_iter = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=True)

        for batch in epoch_iter:
            if batch is None:
                continue
            
            # batch shape: [N_stocks_in_this_day, 48, 6]
            batch = batch.to(args.device)
            
            # 如果某天可用的股票只有 1 只，没法算 Instance Loss，跳过
            if batch.size(0) < 2:
                continue
                
            optimizer.zero_grad()
            # 传参 temporal_unit=4 进行低通滤波
            loss = model.training_loss(batch, temporal_unit=args.temporal_unit)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            valid_batches += 1
            if tqdm is not None:
                epoch_iter.set_postfix(loss=f"{loss.item():.4f}", valid_batches=valid_batches)
            
        if valid_batches == 0:
            raise RuntimeError(
                "本轮没有可用 batch（每天可用股票数可能都小于2），训练未执行。"
                "请检查数据覆盖度或调整 batch 过滤逻辑。"
            )

        mean_loss = total_loss / valid_batches
        print(f"Epoch={epoch} | Loss={mean_loss:.6f} | Valid Days(Batches) used={valid_batches}")

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"检查点已保存至 {save_path}")

if __name__ == "__main__":
    main()
