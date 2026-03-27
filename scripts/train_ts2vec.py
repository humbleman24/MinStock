#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from minmodel.data.market import SlidingWindowDataset
from minmodel.models.ts2vec import TS2Vec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain TS2Vec on 5-minute bars.")
    parser.add_argument("--data-dir", default="data/raw/baostock_5m")
    parser.add_argument("--window-size", type=int, default=96, help="96 bars ~= 2 trading days")
    parser.add_argument("--stride", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--output-dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-path", default="artifacts/ts2vec.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_paths = sorted(str(path) for path in Path(args.data_dir).glob("*_5m.csv"))
    dataset = SlidingWindowDataset(csv_paths=csv_paths, window_size=args.window_size, stride=args.stride)
    if len(dataset) == 0:
        raise RuntimeError("No training windows found. Check raw data and window-size.")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    model = TS2Vec(
        input_dim=6,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        depth=args.depth,
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(args.device)
            optimizer.zero_grad()
            loss = model.training_loss(batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        mean_loss = total_loss / len(loader)
        print(f"epoch={epoch} loss={mean_loss:.6f}")

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"saved ts2vec checkpoint to {save_path}")


if __name__ == "__main__":
    main()
