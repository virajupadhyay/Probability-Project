"""Chunked ETL pipeline: stream Backblaze daily snapshot CSVs from ZIPs into SQLite.

Supports one or more quarterly/annual Backblaze ZIP archives (defaulting to all *.zip
files in data/raw/), using memory-bounded chunked processing (DSA) and normalized
relational tables with post-load indexing (DBMS).
"""

from __future__ import annotations

import argparse
import math
import os
import resource
import sqlite3
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SMART_COLS = [
    "smart_1_raw",
    "smart_3_raw",
    "smart_4_raw",
    "smart_5_raw",
    "smart_7_raw",
    "smart_9_raw",
    "smart_10_raw",
    "smart_12_raw",
    "smart_187_raw",
    "smart_188_raw",
    "smart_190_raw",
    "smart_192_raw",
    "smart_193_raw",
    "smart_194_raw",
    "smart_196_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_199_raw",
    "smart_240_raw",
    "smart_241_raw",
    "smart_242_raw",
]

BASE_COLS = ["date", "serial_number", "model", "capacity_bytes", "failure"]
READ_COLS = BASE_COLS + SMART_COLS


def get_peak_rss_mb() -> float:
    """Return peak resident set size of the current process in MB (macOS/Linux)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if os.uname().sysname == "Darwin":
        return rss / (1024 * 1024)
    return rss / 1024


def create_schema(conn: sqlite3.Connection) -> None:
    """Create normalized tables for models, drives, and daily snapshots."""
    smart_defs = ",\n        ".join(f"{col} INTEGER" for col in SMART_COLS)
    conn.executescript(
        f"""
        DROP TABLE IF EXISTS daily_snapshots;
        DROP TABLE IF EXISTS drives;
        DROP TABLE IF EXISTS models;

        CREATE TABLE models (
            model_id INTEGER PRIMARY KEY,
            model_name TEXT NOT NULL UNIQUE,
            capacity_bytes INTEGER
        );

        CREATE TABLE drives (
            drive_id INTEGER PRIMARY KEY,
            serial_number TEXT NOT NULL UNIQUE,
            model_id INTEGER NOT NULL REFERENCES models(model_id)
        );

        CREATE TABLE daily_snapshots (
            drive_id INTEGER NOT NULL REFERENCES drives(drive_id),
            obs_date TEXT NOT NULL,
            failure INTEGER NOT NULL,
            {smart_defs}
        );
        """
    )


def create_indexes(conn: sqlite3.Connection) -> None:
    """Create indexes after bulk ingestion for fast SQL lifecycle aggregation."""
    conn.executescript(
        """
        CREATE INDEX idx_drives_model ON drives(model_id);
        CREATE INDEX idx_snapshots_drive_date ON daily_snapshots(drive_id, obs_date);
        CREATE INDEX idx_snapshots_date ON daily_snapshots(obs_date);
        CREATE INDEX idx_snapshots_failure ON daily_snapshots(failure) WHERE failure = 1;
        """
    )


def ingest_zips_to_sqlite(
    zip_paths: list[Path],
    db_path: Path,
    chunk_size: int = 50_000,
    max_files: int | None = None,
) -> None:
    """Stream daily CSVs from one or more Backblaze ZIP archives in chunks into SQLite."""
    t_start = time.perf_counter()
    if db_path.exists():
        db_path.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA cache_size = -250000;")

    create_schema(conn)

    # O(1) hash maps to normalize model names and serial numbers while streaming
    model_map: dict[str, int] = {}
    drive_map: dict[str, int] = {}
    next_model_id = 1
    next_drive_id = 1

    placeholders = ", ".join(["?"] * (3 + len(SMART_COLS)))
    insert_snap_sql = (
        f"INSERT INTO daily_snapshots (drive_id, obs_date, failure, {', '.join(SMART_COLS)}) "
        f"VALUES ({placeholders})"
    )

    total_rows = 0
    total_failures = 0
    total_chunks = 0
    total_files_processed = 0
    isnan = math.isnan

    # Collect (zip_path, csv_name) ordered chronologically by filename
    entries: list[tuple[Path, str]] = []
    for zp in sorted(zip_paths):
        with zipfile.ZipFile(zp, "r") as zf:
            csvs = sorted(
                n for n in zf.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")
            )
            for n in csvs:
                entries.append((zp, n))
    entries.sort(key=lambda item: Path(item[1]).name)
    if max_files is not None:
        entries = entries[:max_files]

    print(f"Found {len(entries)} daily CSV files across {len(zip_paths)} ZIP archive(s).")

    open_zips: dict[Path, zipfile.ZipFile] = {zp: zipfile.ZipFile(zp, "r") for zp in zip_paths}
    try:
        for idx, (zp, csv_name) in enumerate(entries, start=1):
            zf = open_zips[zp]
            with zf.open(csv_name, "r") as raw_file:
                header_df = pd.read_csv(raw_file, nrows=0)
                available_cols = [c for c in READ_COLS if c in header_df.columns]
                missing_smart = [c for c in SMART_COLS if c not in header_df.columns]

            with zf.open(csv_name, "r") as raw_file:
                dtype_spec = {
                    "date": "string",
                    "serial_number": "string",
                    "model": "string",
                    "capacity_bytes": "float64",
                    "failure": "int8",
                }
                for col in SMART_COLS:
                    if col in available_cols:
                        dtype_spec[col] = "float64"

                reader = pd.read_csv(
                    raw_file,
                    usecols=available_cols,
                    dtype=dtype_spec,
                    chunksize=chunk_size,
                    low_memory=False,
                )

                for chunk in reader:
                    total_chunks += 1
                    for col in missing_smart:
                        chunk[col] = np.nan

                    chunk = chunk.dropna(subset=["serial_number", "model", "date"])
                    if chunk.empty:
                        continue

                    models_list = chunk["model"].astype(str).tolist()
                    serials_list = chunk["serial_number"].astype(str).tolist()
                    caps_list = chunk["capacity_bytes"].tolist()

                    new_models_batch: list[tuple[int, str, int | None]] = []
                    new_drives_batch: list[tuple[int, str, int]] = []

                    # Register unseen models and drives in O(1)
                    drive_ids = [0] * len(serials_list)
                    for i, (sn, m_name, cap) in enumerate(zip(serials_list, models_list, caps_list)):
                        m_id = model_map.get(m_name)
                        if m_id is None:
                            m_id = next_model_id
                            model_map[m_name] = m_id
                            cap_val = None if isnan(cap) else int(cap)
                            new_models_batch.append((m_id, m_name, cap_val))
                            next_model_id += 1

                        d_id = drive_map.get(sn)
                        if d_id is None:
                            d_id = next_drive_id
                            drive_map[sn] = d_id
                            new_drives_batch.append((d_id, sn, m_id))
                            next_drive_id += 1
                        drive_ids[i] = d_id

                    if new_models_batch:
                        conn.executemany(
                            "INSERT INTO models (model_id, model_name, capacity_bytes) VALUES (?, ?, ?)",
                            new_models_batch,
                        )
                    if new_drives_batch:
                        conn.executemany(
                            "INSERT INTO drives (drive_id, serial_number, model_id) VALUES (?, ?, ?)",
                            new_drives_batch,
                        )

                    dates = chunk["date"].astype(str).tolist()
                    failures = chunk["failure"].astype(int).tolist()
                    smart_arrays = [
                        [None if isnan(v) else int(v) for v in chunk[col].tolist()]
                        for col in SMART_COLS
                    ]

                    rows_to_insert = list(zip(drive_ids, dates, failures, *smart_arrays))
                    conn.executemany(insert_snap_sql, rows_to_insert)

                    total_rows += len(rows_to_insert)
                    total_failures += sum(failures)

            conn.commit()
            total_files_processed = idx
            if idx % 20 == 0 or idx == len(entries):
                elapsed = time.perf_counter() - t_start
                rate = total_rows / elapsed if elapsed > 0 else 0
                print(
                    f"[{idx}/{len(entries)}] {Path(csv_name).name} | "
                    f"rows={total_rows:,} | drives={len(drive_map):,} | "
                    f"failures={total_failures:,} | rate={rate:,.0f} rows/s | "
                    f"peak_rss={get_peak_rss_mb():.1f} MB"
                )
    finally:
        for zf in open_zips.values():
            zf.close()

    print("Building SQLite indexes...")
    t_idx = time.perf_counter()
    create_indexes(conn)
    conn.commit()
    print(f"Indexes created in {time.perf_counter() - t_idx:.1f}s.")

    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("ANALYZE;")
    conn.close()

    total_elapsed = time.perf_counter() - t_start
    db_size_gb = db_path.stat().st_size / (1024 ** 3)
    print(
        f"Done! Loaded {total_rows:,} snapshots from {total_files_processed} files across {total_chunks:,} chunks "
        f"({len(drive_map):,} drives, {len(model_map)} models, {total_failures:,} failures) "
        f"in {total_elapsed:.1f}s. DB size: {db_size_gb:.2f} GB. Peak RSS: {get_peak_rss_mb():.1f} MB."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunked ingestion of Backblaze ZIP archives to SQLite.")
    parser.add_argument(
        "--zips",
        type=Path,
        nargs="+",
        default=None,
        help="One or more ZIP files (defaults to all *.zip in data/raw/).",
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--db", type=Path, default=Path("data/processed/backblaze_h1_2023.db"))
    parser.add_argument("--chunk-size", type=int, default=50_000)
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()

    zip_paths = args.zips if args.zips else sorted(args.raw_dir.glob("*.zip"))
    if not zip_paths:
        raise FileNotFoundError(f"No ZIP files found in {args.raw_dir}")

    ingest_zips_to_sqlite(zip_paths, args.db, chunk_size=args.chunk_size, max_files=args.max_files)


if __name__ == "__main__":
    main()
