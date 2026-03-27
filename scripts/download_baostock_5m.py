#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import baostock as bs
import pandas as pd


DEFAULT_FIELDS = [
    "date",
    "time",
    "code",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "adjustflag",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download 5-minute A-share bars from baostock."
    )
    parser.add_argument(
        "--codes",
        nargs="+",
        required=True,
        help="Stock codes like sh.600000 sz.000001",
    )
    parser.add_argument("--start-date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, help="YYYY-MM-DD")
    parser.add_argument(
        "--output-dir",
        default="data/raw/baostock_5m",
        help="Directory for per-symbol csv files.",
    )
    parser.add_argument(
        "--adjustflag",
        default="3",
        choices=["1", "2", "3"],
        help="1: backward-adjusted, 2: forward-adjusted, 3: unadjusted",
    )
    parser.add_argument(
        "--fields",
        default=",".join(DEFAULT_FIELDS),
        help="Comma-separated baostock fields.",
    )
    return parser.parse_args()


def download_symbol(
    code: str,
    start_date: str,
    end_date: str,
    output_dir: Path,
    fields: str,
    adjustflag: str,
) -> Path:
    rs = bs.query_history_k_data_plus(
        code,
        fields,
        start_date=start_date,
        end_date=end_date,
        frequency="5",
        adjustflag=adjustflag,
    )
    if rs.error_code != "0":
        raise RuntimeError(f"baostock query failed for {code}: {rs.error_msg}")

    rows: list[list[str]] = []
    while rs.next():
        rows.append(rs.get_row_data())

    if not rows:
        raise RuntimeError(
            f"No data returned for {code} between {start_date} and {end_date}."
        )

    df = pd.DataFrame(rows, columns=rs.fields)
    if "time" in df.columns:
        df["time"] = df["time"].astype(str).str.slice(0, 14)
        df["datetime"] = pd.to_datetime(
            df["date"] + " " + df["time"].str.slice(8, 10) + ":" + df["time"].str.slice(10, 12),
            errors="coerce",
        )
        ordered_columns = ["datetime"] + [col for col in df.columns if col != "datetime"]
        df = df[ordered_columns]

    numeric_columns = [
        col
        for col in ["open", "high", "low", "close", "volume", "amount"]
        if col in df.columns
    ]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{code.replace('.', '_')}_5m.csv"
    df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    args = parse_args()
    login_result = bs.login()
    if login_result.error_code != "0":
        raise RuntimeError(f"baostock login failed: {login_result.error_msg}")

    output_dir = Path(args.output_dir)
    try:
        written_files = [
            download_symbol(
                code=code,
                start_date=args.start_date,
                end_date=args.end_date,
                output_dir=output_dir,
                fields=args.fields,
                adjustflag=args.adjustflag,
            )
            for code in args.codes
        ]
    finally:
        bs.logout()

    print("Downloaded files:")
    for path in written_files:
        print(path)


if __name__ == "__main__":
    main()
