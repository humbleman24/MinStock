#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from minmodel.data.market import DEFAULT_FEATURE_COLUMNS, frame_to_features, load_symbol_bars
from minmodel.models.ts2vec import TS2Vec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build daily TS2Vec embeddings from raw 5-minute bars.")
    parser.add_argument("--data-dir", default="data/raw/baostock_5m")
    parser.add_argument("--checkpoint", required=True, help="Path to a trained TS2Vec checkpoint.")
    parser.add_argument("--output-csv", default="data/metadata/daily_embeddings.csv")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--output-dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--future-horizon", type=int, default=1, help="Trading-day horizon for the label.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def encode_day(model: TS2Vec, day_df: pd.DataFrame, device: str) -> torch.Tensor:
    features = frame_to_features(day_df, DEFAULT_FEATURE_COLUMNS).unsqueeze(0).to(device)
    return model.encode(features, pooling="mean").squeeze(0).cpu()


def main() -> None:
    args = parse_args()
    model = TS2Vec(
        input_dim=len(DEFAULT_FEATURE_COLUMNS),
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        depth=args.depth,
    ).to(args.device)
    state = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(state)
    model.eval()

    rows: list[dict[str, object]] = []
    for csv_path in sorted(Path(args.data_dir).glob("*_5m.csv")):
        code = csv_path.stem.replace("_5m", "").replace("_", ".", 1)
        df = load_symbol_bars(csv_path)
        if df.empty:
            continue

        grouped = [group.copy() for _, group in df.groupby(df["date"].dt.date)]
        if len(grouped) <= args.future_horizon:
            continue

        day_records: list[dict[str, object]] = []
        for day_df in grouped:
            embedding = encode_day(model, day_df, args.device)
            day_records.append(
                {
                    "date": day_df["date"].iloc[0].date().isoformat(),
                    "close": float(day_df["close"].iloc[-1]),
                    "embedding": " ".join(f"{value:.8f}" for value in embedding.tolist()),
                }
            )

        for idx in range(len(day_records) - args.future_horizon):
            current = day_records[idx]
            future = day_records[idx + args.future_horizon]
            future_return = future["close"] / current["close"] - 1.0
            rows.append(
                {
                    "code": code,
                    "date": current["date"],
                    "embedding": current["embedding"],
                    "future_return": future_return,
                }
            )

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"saved daily embeddings to {output_path}")


if __name__ == "__main__":
    main()
