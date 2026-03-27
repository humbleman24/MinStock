#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import date
from pathlib import Path

import baostock as bs
import pandas as pd


FIELDS = "date,time,code,open,high,low,close,volume,amount,adjustflag"
DEFAULT_START_DATE = "2019-01-01"

DEFAULT_PREFIX_GROUPS = {
    "sh": ["600", "601", "603", "605", "688", "689"],
    "sz": ["000", "001", "002", "003", "300", "301"],
}

BJ_PREFIX_GROUPS = {
    "bj": [
        "430",
        "431",
        "832",
        "833",
        "834",
        "835",
        "836",
        "837",
        "838",
        "839",
        "870",
        "871",
        "872",
        "873",
        "874",
        "875",
        "876",
        "877",
        "878",
        "879",
        "920",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download full-market 5-minute bars from baostock."
    )
    parser.add_argument("--output-dir", default="data/raw/baostock_5m")
    parser.add_argument("--metadata-dir", default="data/metadata")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=date.today().isoformat())
    parser.add_argument("--adjustflag", default="3", choices=["1", "2", "3"])
    parser.add_argument("--sleep-sec", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-bj", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--retries-per-month",
        type=int,
        default=2,
        help="Retry count for a monthly query before recording an error.",
    )
    return parser.parse_args()


def iter_candidate_codes(include_bj: bool) -> list[str]:
    groups = dict(DEFAULT_PREFIX_GROUPS)
    if include_bj:
        groups.update(BJ_PREFIX_GROUPS)

    codes: list[str] = []
    for exchange, prefixes in groups.items():
        for prefix in prefixes:
            for suffix in range(1000):
                codes.append(f"{exchange}.{prefix}{suffix:03d}")
    return codes


def rows_to_frame(rs: object) -> pd.DataFrame:
    rows: list[list[str]] = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    return pd.DataFrame(rows, columns=rs.fields)


def append_csv_row(csv_path: Path, fieldnames: list[str], row: dict[str, object]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        return []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_processed_codes(manifest_path: Path) -> set[str]:
    rows = read_csv_rows(manifest_path)
    return {row["code"] for row in rows if row.get("code")}


def fetch_stock_basic(code: str) -> dict[str, str] | None:
    rs = bs.query_stock_basic(code=code)
    if rs.error_code != "0":
        return None
    df = rows_to_frame(rs)
    if df.empty:
        return None
    return df.iloc[0].to_dict()


def make_datetime_column(df: pd.DataFrame) -> pd.DataFrame:
    if "time" not in df.columns:
        return df

    df = df.copy()
    df["time"] = df["time"].astype(str).str.slice(0, 14)
    df["datetime"] = pd.to_datetime(
        df["date"]
        + " "
        + df["time"].str.slice(8, 10)
        + ":"
        + df["time"].str.slice(10, 12),
        errors="coerce",
    )
    ordered_columns = ["datetime"] + [col for col in df.columns if col != "datetime"]
    return df[ordered_columns]


def iter_month_chunks(start_date: str, end_date: str) -> list[tuple[str, str]]:
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    chunks: list[tuple[str, str]] = []
    cursor = start_ts
    while cursor <= end_ts:
        month_end = min((cursor + pd.offsets.MonthEnd(0)).normalize(), end_ts)
        chunks.append((cursor.strftime("%Y-%m-%d"), month_end.strftime("%Y-%m-%d")))
        cursor = month_end + pd.Timedelta(days=1)
    return chunks


def load_progress(progress_path: Path) -> dict[str, object]:
    if not progress_path.exists():
        return {}
    return json.loads(progress_path.read_text(encoding="utf-8"))


def write_progress(progress_path: Path, payload: dict[str, object]) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def summarize_downloads(output_dir: Path, manifest_path: Path) -> dict[str, object]:
    csv_files = sorted(output_dir.glob("*_5m.csv"))
    total_bytes = sum(path.stat().st_size for path in csv_files)
    manifest_rows = read_csv_rows(manifest_path)
    total_rows = 0
    status_counts: dict[str, int] = {}
    for row in manifest_rows:
        status = row.get("download_status") or "unknown"
        status_counts[status] = status_counts.get(status, 0) + 1
        try:
            total_rows += int(float(row.get("row_count") or 0))
        except ValueError:
            pass
    return {
        "csv_file_count": len(csv_files),
        "total_size_mb": round(total_bytes / (1024 * 1024), 3),
        "total_rows": total_rows,
        "status_counts": status_counts,
    }


def download_symbol_history(
    code: str,
    start_date: str,
    end_date: str,
    adjustflag: str,
    retries_per_month: int,
    progress_cb: callable | None = None,
) -> tuple[pd.DataFrame, str | None]:
    parts: list[pd.DataFrame] = []
    first_non_empty_month: str | None = None
    cumulative_rows = 0

    for index, (chunk_start, chunk_end) in enumerate(iter_month_chunks(start_date, end_date), start=1):
        last_error: str | None = None
        chunk_df = pd.DataFrame()

        for attempt in range(1, retries_per_month + 2):
            rs = bs.query_history_k_data_plus(
                code,
                FIELDS,
                start_date=chunk_start,
                end_date=chunk_end,
                frequency="5",
                adjustflag=adjustflag,
            )
            chunk_df = rows_to_frame(rs) if rs.error_code == "0" else pd.DataFrame()

            if rs.error_code == "0":
                break

            last_error = f"{rs.error_code}:{rs.error_msg}"
            time.sleep(0.5)

        if progress_cb is not None:
            cumulative_rows += len(chunk_df)
            progress_cb(index, chunk_start, chunk_end, len(chunk_df), cumulative_rows, last_error)

        if last_error is not None and chunk_df.empty:
            raise RuntimeError(
                f"baostock query failed for {code} [{chunk_start}, {chunk_end}] after retries: {last_error}"
            )

        if not chunk_df.empty:
            if first_non_empty_month is None:
                first_non_empty_month = chunk_start
            parts.append(chunk_df)

    if not parts:
        return pd.DataFrame(columns=FIELDS.split(",")), None

    df = pd.concat(parts, ignore_index=True)
    df = make_datetime_column(df)
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.drop_duplicates(subset=["date", "time", "code"]).sort_values(["date", "time"])
    return df.reset_index(drop=True), first_non_empty_month


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    metadata_dir = Path(args.metadata_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = metadata_dir / "download_manifest_v2.csv"
    universe_path = metadata_dir / "stock_universe_v2.csv"
    progress_path = metadata_dir / "download_progress_v2.json"

    manifest_fields = [
        "code",
        "code_name",
        "ipoDate",
        "effective_start_date",
        "outDate",
        "status",
        "download_status",
        "row_count",
        "first_bar_date",
        "last_bar_date",
        "file_path",
        "error",
    ]
    universe_fields = ["code", "code_name", "ipoDate", "outDate", "type", "status"]
    processed_codes = load_processed_codes(manifest_path)

    login_result = bs.login()
    if login_result.error_code != "0":
        raise RuntimeError(f"baostock login failed: {login_result.error_msg}")

    try:
        matched_count = 0
        scanned_count = 0
        for code in iter_candidate_codes(args.include_bj):
            scanned_count += 1
            if code in processed_codes and not args.overwrite:
                continue

            record = fetch_stock_basic(code)
            if record is None or record.get("type") != "1":
                if scanned_count % 2000 == 0:
                    progress_snapshot = summarize_downloads(output_dir, manifest_path)
                    print(
                        f"Scanned {scanned_count} candidate codes, matched {matched_count}, "
                        f"files={progress_snapshot['csv_file_count']}, rows={progress_snapshot['total_rows']}, "
                        f"size_mb={progress_snapshot['total_size_mb']}",
                        flush=True,
                    )
                continue

            matched_count += 1
            append_csv_row(universe_path, universe_fields, record)

            code_name = record["code_name"]
            ipo_date = record["ipoDate"]
            effective_start_date = max(ipo_date, args.start_date)
            out_date = record["outDate"] if record["outDate"] else args.end_date
            file_path = output_dir / f"{code.replace('.', '_')}_5m.csv"

            if file_path.exists() and not args.overwrite:
                manifest_row = {
                    "code": code,
                    "code_name": code_name,
                    "ipoDate": ipo_date,
                    "effective_start_date": effective_start_date,
                    "outDate": record["outDate"],
                    "status": record["status"],
                    "download_status": "skipped_existing",
                    "row_count": "",
                    "first_bar_date": "",
                    "last_bar_date": "",
                    "file_path": str(file_path),
                    "error": "",
                }
                append_csv_row(manifest_path, manifest_fields, manifest_row)
                processed_codes.add(code)
                if args.limit is not None and matched_count >= args.limit:
                    break
                continue

            month_chunks = iter_month_chunks(effective_start_date, out_date)
            print(
                f"[matched={matched_count} scanned={scanned_count}] "
                f"Downloading {code} {code_name} from {effective_start_date} to {out_date} "
                f"({len(month_chunks)} monthly chunks)",
                flush=True,
            )

            def progress_cb(
                chunk_index: int,
                chunk_start: str,
                chunk_end: str,
                row_count: int,
                cumulative_rows: int,
                error: str | None,
            ) -> None:
                snapshot = summarize_downloads(output_dir, manifest_path)
                payload = {
                    "current_code": code,
                    "current_name": code_name,
                    "scanned_count": scanned_count,
                    "matched_count": matched_count,
                    "chunk_index": chunk_index,
                    "chunk_total": len(month_chunks),
                    "chunk_start": chunk_start,
                    "chunk_end": chunk_end,
                    "chunk_row_count": row_count,
                    "current_symbol_rows": cumulative_rows,
                    "chunk_error": error or "",
                    "downloaded_csv_files": snapshot["csv_file_count"],
                    "downloaded_total_rows": snapshot["total_rows"],
                    "downloaded_total_size_mb": snapshot["total_size_mb"],
                    "status_counts": snapshot["status_counts"],
                    "updated_at": pd.Timestamp.now().isoformat(),
                }
                write_progress(progress_path, payload)
                print(
                    f"  chunk {chunk_index}/{len(month_chunks)} {chunk_start}..{chunk_end} "
                    f"rows={row_count} cumulative={cumulative_rows}"
                    + (f" error={error}" if error else ""),
                    flush=True,
                )

            try:
                df, first_non_empty_month = download_symbol_history(
                    code=code,
                    start_date=effective_start_date,
                    end_date=out_date,
                    adjustflag=args.adjustflag,
                    retries_per_month=args.retries_per_month,
                    progress_cb=progress_cb,
                )
                df.to_csv(file_path, index=False)
                first_bar_date = df["date"].iloc[0] if not df.empty else ""
                last_bar_date = df["date"].iloc[-1] if not df.empty else ""
                manifest_row = {
                    "code": code,
                    "code_name": code_name,
                    "ipoDate": ipo_date,
                    "effective_start_date": effective_start_date,
                    "outDate": record["outDate"],
                    "status": record["status"],
                    "download_status": "ok" if not df.empty else "empty",
                    "row_count": len(df),
                    "first_bar_date": first_bar_date or first_non_empty_month or "",
                    "last_bar_date": last_bar_date,
                    "file_path": str(file_path),
                    "error": "",
                }
            except Exception as exc:
                manifest_row = {
                    "code": code,
                    "code_name": code_name,
                    "ipoDate": ipo_date,
                    "effective_start_date": effective_start_date,
                    "outDate": record["outDate"],
                    "status": record["status"],
                    "download_status": "error",
                    "row_count": "",
                    "first_bar_date": "",
                    "last_bar_date": "",
                    "file_path": str(file_path),
                    "error": str(exc),
                }
                print(f"Failed on {code}: {exc}", flush=True)

            append_csv_row(manifest_path, manifest_fields, manifest_row)
            processed_codes.add(code)

            final_snapshot = summarize_downloads(output_dir, manifest_path)
            write_progress(
                progress_path,
                {
                    "current_code": code,
                    "current_name": code_name,
                    "scanned_count": scanned_count,
                    "matched_count": matched_count,
                    "chunk_index": len(month_chunks),
                    "chunk_total": len(month_chunks),
                    "chunk_start": "",
                    "chunk_end": "",
                    "chunk_row_count": 0,
                    "current_symbol_rows": len(df) if 'df' in locals() else 0,
                    "chunk_error": "",
                    "downloaded_csv_files": final_snapshot["csv_file_count"],
                    "downloaded_total_rows": final_snapshot["total_rows"],
                    "downloaded_total_size_mb": final_snapshot["total_size_mb"],
                    "status_counts": final_snapshot["status_counts"],
                    "updated_at": pd.Timestamp.now().isoformat(),
                },
            )

            if args.limit is not None and matched_count >= args.limit:
                break

            time.sleep(args.sleep_sec)

        print("Finished download loop.", flush=True)
    finally:
        bs.logout()


if __name__ == "__main__":
    main()
