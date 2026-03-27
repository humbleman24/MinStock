#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from minmodel.data.market import DailyEmbeddingDataset
from minmodel.models.transformer_predictor import TransformerPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Transformer on TS2Vec embeddings.")
    parser.add_argument("--embedding-csv", required=True, help="CSV with code,date,embedding,future_return")
    parser.add_argument("--sequence-length", type=int, default=20)
    parser.add_argument("--label-horizon", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-path", default="artifacts/transformer_predictor.pt")
    return parser.parse_args()


def parse_embedding(value: str) -> torch.Tensor:
    return torch.tensor([float(x) for x in value.split()], dtype=torch.float32)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.embedding_csv)
    df["embedding"] = df["embedding"].apply(parse_embedding)
    dataset = DailyEmbeddingDataset(
        embedding_table=df,
        sequence_length=args.sequence_length,
        label_horizon=args.label_horizon,
    )
    if len(dataset) == 0:
        raise RuntimeError("No transformer samples found. Check sequence length and labels.")

    first_x, _ = dataset[0]
    model = TransformerPredictor(
        input_dim=first_x.size(-1),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = torch.nn.MSELoss()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for features, labels in loader:
            features = features.to(args.device)
            labels = labels.to(args.device).unsqueeze(-1)
            optimizer.zero_grad()
            preds = model(features)
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        mean_loss = total_loss / len(loader)
        print(f"epoch={epoch} loss={mean_loss:.6f}")

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"saved transformer checkpoint to {save_path}")


if __name__ == "__main__":
    main()
