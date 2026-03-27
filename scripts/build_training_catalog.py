#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import pandas as pd


RAW_DIR = Path("data/raw/baostock_5m")
METADATA_DIR = Path("data/metadata")


def load_symbol_frame(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if df.empty:
        return df
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    return df


def build_catalogs() -> tuple[pd.DataFrame, pd.DataFrame]:
    symbol_records: list[dict[str, object]] = []
    daily_records: list[dict[str, object]] = []

    for csv_path in sorted(RAW_DIR.glob("*_5m.csv")):
        df = load_symbol_frame(csv_path)
        code = csv_path.name.replace("_5m.csv", "").replace("_", ".", 1)

        if df.empty:
            symbol_records.append(
                {
                    "code": code,
                    "file_path": str(csv_path),
                    "row_count": 0,
                    "trading_day_count": 0,
                    "start_datetime": None,
                    "end_datetime": None,
                }
            )
            continue

        symbol_records.append(
            {
                "code": code,
                "file_path": str(csv_path),
                "row_count": len(df),
                "trading_day_count": df["date"].nunique() if "date" in df.columns else None,
                "start_datetime": df["datetime"].min() if "datetime" in df.columns else None,
                "end_datetime": df["datetime"].max() if "datetime" in df.columns else None,
            }
        )

        if "date" in df.columns:
            daily_summary = (
                df.groupby("date", dropna=True)
                .agg(
                    bar_count=("date", "size"),
                    open=("open", "first"),
                    high=("high", "max"),
                    low=("low", "min"),
                    close=("close", "last"),
                    volume=("volume", "sum"),
                    amount=("amount", "sum"),
                    first_bar=("datetime", "min"),
                    last_bar=("datetime", "max"),
                )
                .reset_index()
            )
            daily_summary.insert(0, "code", code)
            daily_records.extend(daily_summary.to_dict(orient="records"))

    return pd.DataFrame(symbol_records), pd.DataFrame(daily_records)


def main() -> None:
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    symbol_catalog, daily_index = build_catalogs()

    symbol_catalog_path = METADATA_DIR / "ts2vec_symbol_catalog.csv"
    daily_index_path = METADATA_DIR / "transformer_daily_index.csv"

    symbol_catalog.to_csv(symbol_catalog_path, index=False)
    daily_index.to_csv(daily_index_path, index=False)

    print(f"Saved symbol catalog to {symbol_catalog_path}")
    print(f"Saved daily index to {daily_index_path}")


if __name__ == "__main__":
    main()
