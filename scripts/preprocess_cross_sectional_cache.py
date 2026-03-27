#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import torch
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from minmodel.data.market_cross_sectional import DEFAULT_FEATURE_COLUMNS, frame_to_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess raw 5m CSVs into cached cross-sectional day tensors.")
    parser.add_argument("--raw-data-dir", default="data/raw/baostock_5m_qfq")
    parser.add_argument("--cache-dir", default="data/processed/cross_sectional_5m_qfq")
    parser.add_argument("--min-seq-len", type=int, default=48)
    parser.add_argument("--min-file-age-sec", type=int, default=120, help="Skip files updated in the last N seconds.")
    parser.add_argument("--max-files", type=int, default=0, help="For smoke test. 0 means all files.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing cache directory.")
    return parser.parse_args()


def pick_sort_columns(df: pd.DataFrame) -> list[str]:
    if "date" in df.columns and "time" in df.columns:
        return ["date", "time"]
    if "date" in df.columns and "datetime" in df.columns:
        return ["date", "datetime"]
    if "date" in df.columns:
        return ["date"]
    raise ValueError("CSV missing required 'date' column")


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_data_dir)
    cache_dir = Path(args.cache_dir)
    tensor_dir = cache_dir / "date_tensors"
    metadata_path = cache_dir / "metadata.json"

    if not raw_dir.exists():
        raise FileNotFoundError(f"raw 数据目录不存在: {raw_dir}")

    if cache_dir.exists() and not args.force:
        raise FileExistsError(f"缓存目录已存在: {cache_dir}，如需覆盖请加 --force")

    if cache_dir.exists() and args.force:
        for p in sorted(cache_dir.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                p.rmdir()

    tensor_dir.mkdir(parents=True, exist_ok=True)

    all_csv_paths = sorted(raw_dir.glob("*_5m.csv"))
    if args.max_files > 0:
        all_csv_paths = all_csv_paths[: args.max_files]
    total_files = len(all_csv_paths)
    if total_files == 0:
        raise RuntimeError(f"未找到 *_5m.csv 文件: {raw_dir}")

    now_ts = datetime.now(timezone.utc).timestamp()
    date_buckets: dict[str, list[torch.Tensor]] = {}
    used_files = 0
    skipped_recent = 0
    skipped_errors = 0
    flush_every_files = 20
    total_dates_written = 0

    def flush_buckets() -> int:
        nonlocal date_buckets
        if not date_buckets:
            return 0
        written_dates = 0
        for date_str, tensors in date_buckets.items():
            if len(tensors) == 0:
                continue
            incoming = torch.stack(tensors, dim=0)  # [N_stocks, 48, 6]
            out_path = tensor_dir / f"{date_str}.pt"
            if out_path.exists():
                existing = torch.load(out_path, map_location="cpu")
                day_tensor = torch.cat([existing, incoming], dim=0)
            else:
                day_tensor = incoming
            torch.save(day_tensor, out_path)
            written_dates += 1
        date_buckets = {}
        return written_dates

    for i, csv_path in enumerate(all_csv_paths, start=1):
        stat = csv_path.stat()
        if now_ts - stat.st_mtime < args.min_file_age_sec:
            skipped_recent += 1
            continue

        if i % 20 == 0 or i == total_files:
            print(f"[{i}/{total_files}] 处理中: {csv_path.name}")

        try:
            df = pd.read_csv(csv_path)
            sort_cols = pick_sort_columns(df)
            df = df.sort_values(sort_cols)

            for date_str, group_df in df.groupby("date", sort=False):
                if len(group_df) < args.min_seq_len:
                    continue
                features = frame_to_features(group_df.iloc[: args.min_seq_len], DEFAULT_FEATURE_COLUMNS)
                date_buckets.setdefault(str(date_str), []).append(features)
            used_files += 1
            if used_files % flush_every_files == 0:
                flushed = flush_buckets()
                total_dates_written += flushed
                print(f"已处理CSV: {used_files} | 本次落盘交易日: {flushed} | 累计落盘交易日: {total_dates_written}")
        except Exception as exc:
            skipped_errors += 1
            print(f"跳过文件 {csv_path.name}: {exc}")

    flushed = flush_buckets()
    total_dates_written += flushed
    if flushed > 0:
        print(f"最终落盘交易日: {flushed} | 累计落盘交易日: {total_dates_written}")

    valid_dates = len(list(tensor_dir.glob("*.pt")))

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_data_dir": str(raw_dir.resolve()),
        "cache_dir": str(cache_dir.resolve()),
        "min_seq_len": args.min_seq_len,
        "feature_columns": DEFAULT_FEATURE_COLUMNS,
        "total_csv_files_seen": total_files,
        "csv_files_used": used_files,
        "csv_files_skipped_recent": skipped_recent,
        "csv_files_skipped_errors": skipped_errors,
        "valid_dates": valid_dates,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("预处理完成。")
    print(f"缓存目录: {cache_dir}")
    print(f"交易日文件数: {valid_dates}")
    print(f"已用CSV: {used_files}, 最近更新跳过: {skipped_recent}, 异常跳过: {skipped_errors}")


if __name__ == "__main__":
    main()
