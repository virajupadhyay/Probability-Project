"""Localhost interactive web dashboard for Hard Drive Reliability & Failure Predictor.

Serves:
  - Fleet survival summaries, Kaplan-Meier vs Weibull/Exponential curves, and diagnostics
  - Log-Rank hypothesis tests and data-center maintenance recommendations
  - Live read-only SQLite explorer over backblaze_q2_2023.db
  - Live 30-day SMART failure probability scorer (HistGradientBoostingClassifier)
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sqlite3
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from smart_predictor import FEATURE_COLS, engineer_features
from dashboard_ui import render_dashboard_html

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
OUT_DIR = ROOT_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
DB_PATH = DATA_DIR / "backblaze_h1_2023.db"
MODEL_CACHE_PATH = OUT_DIR / "hgb_smart_model.joblib"


def load_or_train_smart_model() -> HistGradientBoostingClassifier:
    """Load cached HistGradientBoosting model or train from ml_smart_30d.csv."""
    if MODEL_CACHE_PATH.exists():
        return joblib.load(MODEL_CACHE_PATH)

    df = engineer_features(pd.read_csv(DATA_DIR / "ml_smart_30d.csv"))
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    X_train = train_df[FEATURE_COLS]
    y_train = train_df["failed_next_30d"].to_numpy(dtype=np.int64)
    pos_weight = float((len(y_train) - y_train.sum()) / max(y_train.sum(), 1))
    sample_weights = np.where(y_train == 1, np.sqrt(pos_weight), 1.0)

    hgb = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=50,
        l2_regularization=1.0,
        random_state=42,
    )
    hgb.fit(X_train, y_train, sample_weight=sample_weights)
    joblib.dump(hgb, MODEL_CACHE_PATH)
    return hgb


class AppState:
    """In-memory read-only state loaded at startup for fast HTTP responses."""

    def __init__(self) -> None:
        self.model_summary = pd.read_csv(DATA_DIR / "model_summary.csv")
        self.survival_fits = pd.read_csv(OUT_DIR / "survival_model_fits.csv")
        self.km_curves = pd.read_csv(OUT_DIR / "kaplan_meier_curves.csv")
        self.logrank_tests = pd.read_csv(OUT_DIR / "logrank_tests.csv")
        self.smart_metrics = pd.read_csv(OUT_DIR / "smart_model_metrics.csv")
        self.smart_importance = pd.read_csv(OUT_DIR / "smart_feature_importance.csv")
        self.smart_tiers = pd.read_csv(OUT_DIR / "smart_risk_tiers.csv")
        roc_pr_raw = pd.read_csv(OUT_DIR / "smart_roc_pr_curves.csv")
        roc_pr_compact = {}
        for (model, curve), grp in roc_pr_raw.groupby(["model", "curve"]):
            step = max(1, len(grp) // 50)
            s = grp.iloc[::step]
            if len(s) and s.iloc[-1]["x"] != grp.iloc[-1]["x"]:
                s = pd.concat([s, grp.iloc[[-1]]])
            roc_pr_compact.setdefault(curve, {})[model] = [
                [round(float(r.x), 4), round(float(r.y), 4)] for r in s.itertuples()
            ]
        self.smart_roc_pr = roc_pr_compact
        self.hgb_model = load_or_train_smart_model()

        # Sample drives from test split for one-click presets
        ml_df = pd.read_csv(DATA_DIR / "ml_smart_30d.csv", nrows=120_000)
        ml_df = engineer_features(ml_df)
        self.sample_healthy = (
            ml_df[ml_df["failed_next_30d"] == 0].iloc[0][FEATURE_COLS].fillna(0).to_dict()
        )
        # Load a few actual future failures from the tail of ml_smart_30d.csv
        ro_conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            test_fails = pd.read_sql_query(
                """
                SELECT l.model_name, l.capacity_bytes / 1e12 AS capacity_tb,
                       l.max_smart_5 AS smart_5_curr, l.max_smart_187 AS smart_187_curr,
                       l.max_smart_188 AS smart_188_curr, l.max_smart_197 AS smart_197_curr,
                       l.max_smart_198 AS smart_198_curr, l.exit_poh AS smart_9_curr,
                       COALESCE(l.mean_temp_c, 32) AS smart_194_curr
                FROM drive_lifecycles l
                WHERE l.failed = 1 AND l.max_smart_5 > 0
                LIMIT 5
                """,
                ro_conn,
            )
        finally:
            ro_conn.close()
        self.sample_at_risk = test_fails.to_dict(orient="records")


HTML_PAGE = render_dashboard_html(mode="server")


def make_handler(state: AppState):
    class DashboardHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path.startswith("/figures/"):
                fname = Path(parsed.path).name
                fpath = FIG_DIR / fname
                if fpath.exists() and fpath.is_file():
                    ctype, _ = mimetypes.guess_type(fpath.name)
                    data = fpath.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", ctype or "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            if parsed.path == "/api/overview":
                hgb_row = state.smart_metrics[state.smart_metrics["model"] == "HistGradientBoosting"].iloc[0]
                total_drives = int(state.model_summary["total_drives"].sum())
                total_failures = int(state.model_summary["failed_drives"].sum())
                conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
                total_snapshots, total_days = conn.execute(
                    "SELECT COUNT(*), COUNT(DISTINCT obs_date) FROM daily_snapshots"
                ).fetchone()
                daily_counts = pd.read_sql_query(
                    "SELECT obs_date, COUNT(*) AS snapshots, SUM(failure) AS daily_failures "
                    "FROM daily_snapshots GROUP BY obs_date ORDER BY obs_date",
                    conn,
                )
                conn.close()
                self._send_json(
                    {
                        "kpis": {
                            "total_snapshots": int(total_snapshots),
                            "total_days": int(total_days),
                            "total_drives": total_drives,
                            "total_models": int(len(state.model_summary)),
                            "total_failures": total_failures,
                            "censoring_pct": 100.0 * (1.0 - total_failures / max(total_drives, 1)),
                            "best_roc_auc": float(hgb_row["roc_auc"]),
                            "recall_top1": float(hgb_row["recall_top_1pct"]),
                        },
                        "fits": state.survival_fits.to_dict(orient="records"),
                        "logrank": state.logrank_tests.to_dict(orient="records"),
                        "smart_metrics": state.smart_metrics.to_dict(orient="records"),
                        "smart_importance": state.smart_importance.to_dict(orient="records"),
                        "smart_roc_pr": state.smart_roc_pr,
                        "daily_counts": daily_counts.fillna(0).to_dict(orient="records"),
                        "model_summary": state.model_summary.fillna(0).to_dict(orient="records"),
                    }
                )
                return

            if parsed.path == "/api/survival":
                qs = urllib.parse.parse_qs(parsed.query)
                model = qs.get("model", [state.survival_fits["model_name"].iloc[0]])[0]
                meta = state.survival_fits[state.survival_fits["model_name"] == model]
                if meta.empty:
                    self._send_json({"error": "Model not found"}, status=404)
                    return
                pts = state.km_curves[state.km_curves["model_name"] == model]
                self._send_json(
                    {
                        "meta": meta.iloc[0].to_dict(),
                        "points": pts[["time_days", "survival", "ci_lower", "ci_upper", "s_weibull", "s_exp"]].to_dict(
                            orient="records"
                        ),
                    }
                )
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))

            if self.path == "/api/predict":
                row = {col: np.nan for col in FEATURE_COLS}
                row.update(state.sample_healthy)
                for k, v in payload.items():
                    if k in row:
                        row[k] = float(v)
                X = pd.DataFrame([row])[FEATURE_COLS]
                prob = float(state.hgb_model.predict_proba(X)[0, 1])
                if prob >= 0.291:
                    tier = "RED ALERT (Top 1% Risk Tier)"
                    rec = "Immediate data evacuation and hot-swap scheduled (historically ~6.80% 30-day failure rate)."
                elif prob >= 0.059:
                    tier = "AMBER WATCH (Top 2-10% Risk Tier)"
                    rec = "Increase SMART polling frequency and queue for next maintenance window."
                else:
                    tier = "HEALTHY (Low-Risk Tier)"
                    rec = "Normal operation; standard daily snapshot monitoring."
                self._send_json({"prob": prob, "tier": tier, "recommendation": rec})
                return

            if self.path == "/api/sql":
                import time

                q = str(payload.get("query", "")).strip()
                if not q.lower().startswith("select"):
                    self._send_json({"error": "Only read-only SELECT queries are permitted."}, status=400)
                    return
                t0 = time.perf_counter()
                try:
                    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
                    cur = conn.execute(q)
                    cols = [d[0] for d in cur.description] if cur.description else []
                    rows = cur.fetchmany(100)
                    conn.close()
                    self._send_json(
                        {
                            "columns": cols,
                            "rows": [list(r) for r in rows],
                            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                        }
                    )
                except sqlite3.Error as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return DashboardHandler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Reliability & Failure Predictor dashboard on localhost.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()

    print("Loading datasets and SMART failure predictor...")
    state = AppState()
    server = ReusableThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Serving Reliability & Failure Predictor Dashboard at http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
