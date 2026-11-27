"""Build a compact self-contained static web bundle in deploy/ for Cloudflare Workers.

Exports precomputed H1 2023 survival/SQL summaries, compact KM curves, Log-Rank tests,
ROC/PR curve points, WebP logo assets, and trained Logistic Regression SMART risk weights.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dashboard_ui import render_dashboard_html
from smart_predictor import FEATURE_COLS, engineer_features

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "outputs"
DEPLOY_DIR = ROOT / "deploy"


def train_exportable_logistic_model() -> dict:
    """Train LogisticRegression(log1p) on H1 2023 train landmarks and export weights."""
    df = engineer_features(pd.read_csv(DATA_DIR / "ml_smart_30d.csv"))
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    X_train = np.log1p(np.clip(train_df[FEATURE_COLS].to_numpy(dtype=np.float64), 0, None))
    y_train = train_df["failed_next_30d"].to_numpy(dtype=np.int64)

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", C=0.5, random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)

    defaults = train_df[FEATURE_COLS].median().fillna(0).to_dict()
    return {
        "features": FEATURE_COLS,
        "medians": [round(float(v), 5) for v in pipe.named_steps["imputer"].statistics_],
        "means": [round(float(v), 5) for v in pipe.named_steps["scaler"].mean_],
        "scales": [round(float(v), 5) for v in pipe.named_steps["scaler"].scale_],
        "coefs": [round(float(v), 5) for v in pipe.named_steps["clf"].coef_[0]],
        "intercept": round(float(pipe.named_steps["clf"].intercept_[0]), 5),
        "defaults": {k: round(float(v), 4) for k, v in defaults.items()},
    }


def build_bundle() -> None:
    if DEPLOY_DIR.exists():
        shutil.rmtree(DEPLOY_DIR)
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    fig_out = DEPLOY_DIR / "figures"
    fig_out.mkdir(parents=True, exist_ok=True)
    for asset in list((OUT_DIR / "figures").glob("*.webp")) + list((OUT_DIR / "figures").glob("fig*.png")):
        shutil.copy2(asset, fig_out / asset.name)

    model_summary = pd.read_csv(DATA_DIR / "model_summary.csv")
    survival_fits = pd.read_csv(OUT_DIR / "survival_model_fits.csv")
    km_curves = pd.read_csv(OUT_DIR / "kaplan_meier_curves.csv")
    logrank = pd.read_csv(OUT_DIR / "logrank_tests.csv")
    smart_metrics = pd.read_csv(OUT_DIR / "smart_model_metrics.csv")
    smart_importance = pd.read_csv(OUT_DIR / "smart_feature_importance.csv")
    roc_pr_raw = pd.read_csv(OUT_DIR / "smart_roc_pr_curves.csv")

    ro_conn = sqlite3.connect(f"file:{DATA_DIR / 'backblaze_h1_2023.db'}?mode=ro", uri=True)
    try:
        total_snapshots, total_days = ro_conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT obs_date) FROM daily_snapshots"
        ).fetchone()
        daily_counts = pd.read_sql_query(
            "SELECT obs_date, COUNT(*) AS snapshots, SUM(failure) AS daily_failures "
            "FROM daily_snapshots GROUP BY obs_date ORDER BY obs_date",
            ro_conn,
        )
        failed_vs_healthy = pd.read_sql_query(
            "SELECT failed, COUNT(*) AS drives, ROUND(AVG(exit_poh)/24.0, 1) AS avg_age_days, "
            "ROUND(AVG(max_smart_5), 2) AS avg_reallocated, ROUND(AVG(max_smart_187), 2) AS avg_uncorr "
            "FROM drive_lifecycles GROUP BY failed",
            ro_conn,
        )
    finally:
        ro_conn.close()

    total_drives = int(model_summary["total_drives"].sum())
    total_failures = int(model_summary["failed_drives"].sum())
    hgb_row = smart_metrics[smart_metrics["model"] == "HistGradientBoosting"].iloc[0]

    # Compact KM curves: 50 evenly spaced points per model with [t, S, ci_low, ci_high]
    km_grouped = {}
    for m, grp in km_curves.groupby("model_name"):
        step = max(1, len(grp) // 50)
        s = grp.iloc[::step]
        if len(s) and s.iloc[-1]["time_days"] != grp.iloc[-1]["time_days"]:
            s = pd.concat([s, grp.iloc[[-1]]])
        km_grouped[m] = [
            [
                round(float(r.time_days), 1),
                round(float(r.survival), 5),
                round(float(r.ci_lower), 5),
                round(float(r.ci_upper), 5),
            ]
            for r in s.itertuples()
        ]

    # Compact ROC / PR curves
    roc_pr_compact: dict[str, dict[str, list[list[float]]]] = {}
    for (model, curve), grp in roc_pr_raw.groupby(["model", "curve"]):
        step = max(1, len(grp) // 50)
        s = grp.iloc[::step]
        if len(s) and s.iloc[-1]["x"] != grp.iloc[-1]["x"]:
            s = pd.concat([s, grp.iloc[[-1]]])
        roc_pr_compact.setdefault(curve, {})[model] = [
            [round(float(r.x), 4), round(float(r.y), 4)] for r in s.itertuples()
        ]

    lr_model = train_exportable_logistic_model()

    bundle = {
        "kpis": {
            "total_snapshots": int(total_snapshots),
            "total_days": int(total_days),
            "total_drives": total_drives,
            "total_models": int(len(model_summary)),
            "total_failures": total_failures,
            "censoring_pct": round(100.0 * (1.0 - total_failures / max(total_drives, 1)), 3),
            "best_roc_auc": round(float(hgb_row["roc_auc"]), 4),
            "recall_top1": round(float(hgb_row["recall_top_1pct"]), 4),
        },
        "fits": survival_fits.to_dict(orient="records"),
        "km_by_model": km_grouped,
        "logrank": logrank.to_dict(orient="records"),
        "smart_metrics": smart_metrics.to_dict(orient="records"),
        "smart_importance": smart_importance.to_dict(orient="records"),
        "smart_roc_pr": roc_pr_compact,
        "lr_weights": lr_model,
        "sql_views": {
            "model_summary": model_summary.fillna(0).to_dict(orient="records"),
            "failed_vs_healthy": failed_vs_healthy.fillna(0).to_dict(orient="records"),
            "daily_counts": daily_counts.fillna(0).to_dict(orient="records"),
        },
    }

    (DEPLOY_DIR / "data.json").write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    (DEPLOY_DIR / "index.html").write_text(render_dashboard_html(mode="static"), encoding="utf-8")

    core_kb = (
        (DEPLOY_DIR / "index.html").stat().st_size
        + (DEPLOY_DIR / "data.json").stat().st_size
        + (fig_out / "logo_banner.webp").stat().st_size
        + (fig_out / "logo_mark.webp").stat().st_size
    ) / 1024
    total_mb = sum(p.stat().st_size for p in DEPLOY_DIR.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"Built deploy bundle: core edge assets = {core_kb:.1f} KB | total with PNGs = {total_mb:.2f} MB.")


if __name__ == "__main__":
    build_bundle()
