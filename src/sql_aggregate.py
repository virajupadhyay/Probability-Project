"""SQL aggregation layer for Backblaze Q2 2023 SQLite database.

Builds:
1. `drive_lifecycles`: Per-drive survival table (entry/exit power-on hours,
   observation window, failure indicator, and lifetime SMART extremes).
2. `model_summary`: Per-model fleet reliability summary (drives, failures,
   drive-days at risk, annualized failure rate, age quartiles).
3. `ml_smart_30d_dataset`: Leak-free temporal landmark features (14-day lookback
   SMART stats + 30-day forward failure target) for train and test cutoffs.
"""

from __future__ import annotations

import argparse
import sqlite3
import time
from pathlib import Path

import pandas as pd


def build_lifecycle_and_model_tables(conn: sqlite3.Connection) -> None:
    """Aggregate daily_snapshots into drive_lifecycles and model_summary via SQL."""
    t0 = time.perf_counter()
    conn.executescript(
        """
        DROP TABLE IF EXISTS drive_lifecycles;
        CREATE TABLE drive_lifecycles AS
        SELECT
            d.drive_id,
            d.serial_number,
            m.model_id,
            m.model_name,
            m.capacity_bytes,
            MIN(s.obs_date) AS first_date,
            MAX(s.obs_date) AS last_date,
            COUNT(*) AS obs_days,
            CAST(julianday(MAX(s.obs_date)) - julianday(MIN(s.obs_date)) + 1 AS INTEGER) AS span_days,
            MAX(s.failure) AS failed,
            MAX(CASE WHEN s.failure = 1 THEN s.obs_date END) AS failure_date,
            MIN(CASE WHEN s.smart_9_raw BETWEEN 0 AND 200000 THEN s.smart_9_raw END) AS entry_poh,
            MAX(CASE WHEN s.smart_9_raw BETWEEN 0 AND 200000 THEN s.smart_9_raw END) AS exit_poh,
            AVG(CASE WHEN s.smart_194_raw BETWEEN 5 AND 80 THEN s.smart_194_raw END) AS mean_temp_c,
            MAX(s.smart_5_raw) AS max_smart_5,
            MAX(s.smart_187_raw) AS max_smart_187,
            MAX(s.smart_188_raw) AS max_smart_188,
            MAX(s.smart_197_raw) AS max_smart_197,
            MAX(s.smart_198_raw) AS max_smart_198
        FROM daily_snapshots s
        JOIN drives d ON s.drive_id = d.drive_id
        JOIN models m ON d.model_id = m.model_id
        GROUP BY d.drive_id, d.serial_number, m.model_id, m.model_name, m.capacity_bytes;

        CREATE INDEX idx_lifecycles_model ON drive_lifecycles(model_name);
        CREATE INDEX idx_lifecycles_failed ON drive_lifecycles(failed);

        DROP TABLE IF EXISTS model_summary;
        CREATE TABLE model_summary AS
        SELECT
            model_id,
            model_name,
            ROUND(capacity_bytes / 1e12, 2) AS capacity_tb,
            COUNT(*) AS total_drives,
            SUM(failed) AS failed_drives,
            SUM(obs_days) AS total_drive_days,
            ROUND(365.0 * SUM(failed) / NULLIF(SUM(obs_days), 0) * 100.0, 3) AS afr_pct,
            ROUND(1e6 * SUM(failed) / NULLIF(SUM(obs_days) * 24.0, 0), 3) AS fail_rate_per_million_hrs,
            ROUND(MIN(entry_poh) / 24.0, 1) AS min_entry_days,
            ROUND(AVG(entry_poh) / 24.0, 1) AS mean_entry_days,
            ROUND(AVG(exit_poh) / 24.0, 1) AS mean_exit_days,
            ROUND(MAX(exit_poh) / 24.0, 1) AS max_exit_days
        FROM drive_lifecycles
        WHERE entry_poh IS NOT NULL AND exit_poh IS NOT NULL AND exit_poh >= entry_poh
        GROUP BY model_id, model_name, capacity_bytes
        ORDER BY failed_drives DESC, total_drives DESC;
        """
    )
    conn.commit()
    print(f"Built drive_lifecycles & model_summary in {time.perf_counter() - t0:.1f}s.")


def build_ml_landmark_dataset(conn: sqlite3.Connection, out_csv: Path) -> None:
    """Create leak-free temporal landmark dataset for next-30-day SMART failure prediction.

    Landmarks:
      - 2023-04-15 (train): 14-day lookback [2023-04-02..2023-04-15], target failed in (2023-04-15..2023-05-15]
      - 2023-05-01 (train): 14-day lookback [2023-04-18..2023-05-01], target failed in (2023-05-01..2023-05-31]
      - 2023-05-31 (test):  14-day lookback [2023-05-18..2023-05-31], target failed in (2023-05-31..2023-06-30]
    """
    t0 = time.perf_counter()
    landmarks = [
        ("train", "2023-01-18", "2023-02-01", "2023-03-03"),
        ("train", "2023-02-15", "2023-03-01", "2023-03-31"),
        ("train", "2023-03-18", "2023-04-01", "2023-05-01"),
        ("train", "2023-04-18", "2023-05-01", "2023-05-31"),
        ("test", "2023-05-18", "2023-05-31", "2023-06-30"),
    ]

    frames: list[pd.DataFrame] = []
    for split, win_start, cutoff, horizon_end in landmarks:
        sql = """
        WITH window_stats AS (
            SELECT
                s.drive_id,
                COUNT(*) AS window_days,
                MAX(CASE WHEN s.obs_date = ? THEN 1 ELSE 0 END) AS present_on_cutoff,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_1_raw END) AS smart_1_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_4_raw END) AS smart_4_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_5_raw END) AS smart_5_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_7_raw END) AS smart_7_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_9_raw END) AS smart_9_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_10_raw END) AS smart_10_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_12_raw END) AS smart_12_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_187_raw END) AS smart_187_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_188_raw END) AS smart_188_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_192_raw END) AS smart_192_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_193_raw END) AS smart_193_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_194_raw END) AS smart_194_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_196_raw END) AS smart_196_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_197_raw END) AS smart_197_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_198_raw END) AS smart_198_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_199_raw END) AS smart_199_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_240_raw END) AS smart_240_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_241_raw END) AS smart_241_curr,
                MAX(CASE WHEN s.obs_date = ? THEN s.smart_242_raw END) AS smart_242_curr,
                MAX(s.smart_5_raw) - MIN(s.smart_5_raw) AS smart_5_delta14,
                MAX(s.smart_187_raw) - MIN(s.smart_187_raw) AS smart_187_delta14,
                MAX(s.smart_188_raw) - MIN(s.smart_188_raw) AS smart_188_delta14,
                MAX(s.smart_197_raw) - MIN(s.smart_197_raw) AS smart_197_delta14,
                MAX(s.smart_198_raw) - MIN(s.smart_198_raw) AS smart_198_delta14,
                MAX(s.smart_199_raw) - MIN(s.smart_199_raw) AS smart_199_delta14,
                AVG(CASE WHEN s.smart_194_raw BETWEEN 5 AND 80 THEN s.smart_194_raw END) AS smart_194_mean14,
                MAX(CASE WHEN s.smart_194_raw BETWEEN 5 AND 80 THEN s.smart_194_raw END) AS smart_194_max14,
                MAX(s.failure) AS failed_in_lookback
            FROM daily_snapshots s
            WHERE s.obs_date BETWEEN ? AND ?
            GROUP BY s.drive_id
        )
        SELECT
            ? AS split,
            ? AS cutoff_date,
            l.drive_id,
            l.model_name,
            l.capacity_bytes,
            w.smart_1_curr,
            w.smart_4_curr,
            w.smart_5_curr,
            w.smart_7_curr,
            w.smart_9_curr,
            w.smart_10_curr,
            w.smart_12_curr,
            w.smart_187_curr,
            w.smart_188_curr,
            w.smart_192_curr,
            w.smart_193_curr,
            w.smart_194_curr,
            w.smart_196_curr,
            w.smart_197_curr,
            w.smart_198_curr,
            w.smart_199_curr,
            w.smart_240_curr,
            w.smart_241_curr,
            w.smart_242_curr,
            w.smart_5_delta14,
            w.smart_187_delta14,
            w.smart_188_delta14,
            w.smart_197_delta14,
            w.smart_198_delta14,
            w.smart_199_delta14,
            w.smart_194_mean14,
            w.smart_194_max14,
            CASE
                WHEN l.failed = 1 AND l.failure_date > ? AND l.failure_date <= ? THEN 1
                ELSE 0
            END AS failed_next_30d
        FROM window_stats w
        JOIN drive_lifecycles l ON w.drive_id = l.drive_id
        WHERE w.present_on_cutoff = 1
          AND w.failed_in_lookback = 0
          AND (l.failed = 0 OR l.failure_date > ?)
        """
        params = (
            [cutoff] * 20
            + [win_start, cutoff]
            + [split, cutoff, cutoff, horizon_end, cutoff]
        )
        df = pd.read_sql_query(sql, conn, params=params)
        print(
            f"Landmark {cutoff} ({split}): {len(df):,} drives at risk, "
            f"{int(df['failed_next_30d'].sum())} failures in next 30d."
        )
        frames.append(df)

    full_ml = pd.concat(frames, ignore_index=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    full_ml.to_csv(out_csv, index=False)
    print(f"Saved ML landmark dataset ({len(full_ml):,} rows) to {out_csv} in {time.perf_counter() - t0:.1f}s.")


def export_summary_csvs(conn: sqlite3.Connection, out_dir: Path) -> None:
    """Export drive_lifecycles and model_summary for downstream statistical analysis."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model_df = pd.read_sql_query("SELECT * FROM model_summary", conn)
    model_df.to_csv(out_dir / "model_summary.csv", index=False)

    life_df = pd.read_sql_query(
        """
        SELECT
            drive_id, serial_number, model_name, capacity_bytes,
            first_date, last_date, obs_days, span_days, failed, failure_date,
            entry_poh, exit_poh, mean_temp_c,
            max_smart_5, max_smart_187, max_smart_188, max_smart_197, max_smart_198
        FROM drive_lifecycles
        WHERE entry_poh IS NOT NULL
          AND exit_poh IS NOT NULL
          AND exit_poh >= entry_poh
        """,
        conn,
    )
    life_df.to_csv(out_dir / "drive_lifecycles.csv", index=False)
    print(f"Exported model_summary ({len(model_df)} models) and drive_lifecycles ({len(life_df):,} drives).")


def main() -> None:
    parser = argparse.ArgumentParser(description="SQL aggregation for Backblaze SQLite database.")
    parser.add_argument("--db", type=Path, default=Path("data/processed/backblaze_h1_2023.db"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA cache_size = -200000;")

    build_lifecycle_and_model_tables(conn)
    export_summary_csvs(conn, args.out_dir)
    build_ml_landmark_dataset(conn, args.out_dir / "ml_smart_30d.csv")
    conn.close()


if __name__ == "__main__":
    main()
