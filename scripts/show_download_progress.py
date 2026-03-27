#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show baostock download progress.")
    parser.add_argument("--metadata-dir", default="data/metadata")
    parser.add_argument("--raw-dir", default="data/raw/baostock_5m")
    parser.add_argument("--progress-file", default="download_progress_v2.json")
    parser.add_argument("--manifest-file", default="download_manifest_v2.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata_dir = Path(args.metadata_dir)
    progress_path = metadata_dir / args.progress_file
    manifest_path = metadata_dir / args.manifest_file
    raw_dir = Path(args.raw_dir)

    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        print("Current progress:")
        for key in [
            "current_code",
            "current_name",
            "scanned_count",
            "matched_count",
            "chunk_index",
            "chunk_total",
            "chunk_start",
            "chunk_end",
            "chunk_row_count",
            "current_symbol_rows",
            "chunk_error",
            "downloaded_csv_files",
            "downloaded_total_rows",
            "downloaded_total_size_mb",
            "updated_at",
        ]:
            print(f"  {key}: {progress.get(key, '')}")
    else:
        print("Current progress: no progress file yet")

    print()
    csv_files = sorted(raw_dir.glob("*_5m.csv"))
    total_bytes = sum(path.stat().st_size for path in csv_files)
    print(f"Downloaded csv files: {len(csv_files)}")
    print(f"Downloaded size (MB): {total_bytes / (1024 * 1024):.3f}")

    if manifest_path.exists():
        import csv

        with manifest_path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if rows:
            status_counts: dict[str, int] = {}
            total_rows = 0
            for row in rows:
                status = row.get("download_status") or "unknown"
                status_counts[status] = status_counts.get(status, 0) + 1
                try:
                    total_rows += int(float(row.get("row_count") or 0))
                except ValueError:
                    pass
            print("Manifest status counts:")
            for status, count in status_counts.items():
                print(f"  {status}: {count}")
            print(f"Manifest total rows: {total_rows}")
            print("Most recent manifest entries:")
            for row in rows[-5:]:
                print(f"  {row}")
        else:
            print("Manifest exists but is empty")
    else:
        print("Manifest file does not exist yet")


if __name__ == "__main__":
    main()
