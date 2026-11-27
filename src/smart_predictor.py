"""Stretch Goal: Predict next-30-day hard drive failure using SMART attributes.

Uses a strictly leak-free temporal train/test split built via SQL landmark queries:
  - Train landmarks: 2023-04-15 and 2023-05-01 (predicting failures in next 30 days)
  - Future Holdout Test landmark: 2023-05-31 (predicting failures in 2023-06-01..2023-06-30)

Compares Logistic Regression (with class weighting) vs HistGradientBoostingClassifier
and RandomForestClassifier, evaluating ROC-AUC, PR-AUC, Recall@Top-K% fleet flagged,
and permutation feature importance.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "capacity_tb",
    "smart_1_curr",
    "smart_4_curr",
    "smart_5_curr",
    "smart_7_curr",
    "smart_9_curr",
    "smart_10_curr",
    "smart_12_curr",
    "smart_187_curr",
    "smart_188_curr",
    "smart_192_curr",
    "smart_193_curr",
    "smart_194_curr",
    "smart_196_curr",
    "smart_197_curr",
    "smart_198_curr",
    "smart_199_curr",
    "smart_240_curr",
    "smart_241_curr",
    "smart_242_curr",
    "smart_5_delta14",
    "smart_187_delta14",
    "smart_188_delta14",
    "smart_197_delta14",
    "smart_198_delta14",
    "smart_199_delta14",
    "smart_194_mean14",
    "smart_194_max14",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean outliers and derive interpretable SMART features."""
    out = df.copy()
    out["capacity_tb"] = out["capacity_bytes"].astype(np.float64) / 1e12

    # Sanitize temperatures and power-on hours
    for col in ["smart_194_curr", "smart_194_mean14", "smart_194_max14"]:
        out.loc[(out[col] < 5) | (out[col] > 80), col] = np.nan
    out.loc[(out["smart_9_curr"] < 0) | (out["smart_9_curr"] > 200000), "smart_9_curr"] = np.nan

    # Log-transform heavy-tailed error counters as complementary features
    for col in ["smart_5_curr", "smart_187_curr", "smart_188_curr", "smart_197_curr", "smart_198_curr"]:
        out[col] = np.clip(out[col].astype(np.float64), 0, None)
    return out


def recall_at_top_pct(y_true: np.ndarray, y_prob: np.ndarray, pct: float) -> tuple[float, float]:
    """Compute recall and precision when flagging the top `pct`% highest-risk drives."""
    k = max(1, int(np.ceil(len(y_true) * pct / 100.0)))
    idx = np.argsort(y_prob)[::-1][:k]
    tp = float(np.sum(y_true[idx]))
    recall = tp / float(np.sum(y_true)) if np.sum(y_true) > 0 else 0.0
    precision = tp / float(k)
    return recall, precision


def evaluate_predictions(
    name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float | str]:
    """Compute standard + operational alert metrics for rare-event failure prediction."""
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))
    rec_1, prec_1 = recall_at_top_pct(y_true, y_prob, 1.0)
    rec_2, prec_2 = recall_at_top_pct(y_true, y_prob, 2.0)
    rec_5, prec_5 = recall_at_top_pct(y_true, y_prob, 5.0)

    return {
        "model": name,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "baseline_prevalence": float(np.mean(y_true)),
        "pr_lift": float(pr_auc / max(np.mean(y_true), 1e-9)),
        "brier_score": brier,
        "recall_top_1pct": rec_1,
        "precision_top_1pct": prec_1,
        "recall_top_2pct": rec_2,
        "precision_top_2pct": prec_2,
        "recall_top_5pct": rec_5,
        "precision_top_5pct": prec_5,
    }


def run_smart_prediction(ml_csv: Path, out_dir: Path) -> None:
    """Train and evaluate next-30-day SMART failure classifiers on temporal split."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ml_csv)
    df = engineer_features(df)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    X_train = train_df[FEATURE_COLS]
    y_train = train_df["failed_next_30d"].to_numpy(dtype=np.int64)
    X_test = test_df[FEATURE_COLS]
    y_test = test_df["failed_next_30d"].to_numpy(dtype=np.int64)

    print(
        f"Train rows: {len(X_train):,} (pos={y_train.sum()}, rate={y_train.mean()*100:.3f}%) | "
        f"Test rows: {len(X_test):,} (pos={y_test.sum()}, rate={y_test.mean()*100:.3f}%)"
    )

    # 1. Logistic Regression baseline (log1p-scaled counters + median imputation)
    X_train_lr = np.log1p(np.clip(X_train.to_numpy(dtype=np.float64), 0, None))
    X_test_lr = np.log1p(np.clip(X_test.to_numpy(dtype=np.float64), 0, None))
    lr_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, class_weight="balanced", C=0.5, random_state=42)),
        ]
    )
    lr_pipe.fit(X_train_lr, y_train)
    prob_lr = lr_pipe.predict_proba(X_test_lr)[:, 1]

    # 2. HistGradientBoostingClassifier (native NaN handling + class sample weights)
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
    prob_hgb = hgb.predict_proba(X_test)[:, 1]

    # 3. RandomForestClassifier (downsampled negatives for fast, calibrated trees + balanced weight)
    rng = np.random.default_rng(42)
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    sampled_neg = rng.choice(neg_idx, size=min(len(neg_idx), len(pos_idx) * 30), replace=False)
    rf_idx = np.concatenate([pos_idx, sampled_neg])
    rf_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_leaf=20,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train.iloc[rf_idx], y_train[rf_idx])
    prob_rf = rf_pipe.predict_proba(X_test)[:, 1]

    metrics = [
        evaluate_predictions("Logistic Regression", y_test, prob_lr),
        evaluate_predictions("HistGradientBoosting", y_test, prob_hgb),
        evaluate_predictions("Random Forest (30:1 subsampled)", y_test, prob_rf),
    ]
    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(out_dir / "smart_model_metrics.csv", index=False)

    # Save ROC & PR curves for plotting (binned smoothly across x in [0, 1])
    curve_rows = []
    for m_name, probs in [("Logistic Regression", prob_lr), ("HistGradientBoosting", prob_hgb), ("Random Forest", prob_rf)]:
        fpr, tpr, _ = roc_curve(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        roc_grid = np.linspace(0.0, 1.0, 250)
        tpr_interp = np.interp(roc_grid, fpr, tpr)
        for f, t in zip(roc_grid, tpr_interp):
            curve_rows.append({"model": m_name, "curve": "ROC", "x": float(f), "y": float(t)})

        # rec is descending; reverse to ascending for interpolation from 0 to 1
        rec_asc = rec[::-1]
        prec_asc = prec[::-1]
        pr_grid = np.linspace(0.0, 1.0, 250)
        prec_interp = np.interp(pr_grid, rec_asc, prec_asc)
        for r, p in zip(pr_grid, prec_interp):
            curve_rows.append({"model": m_name, "curve": "PR", "x": float(r), "y": float(p)})
    pd.DataFrame(curve_rows).to_csv(out_dir / "smart_roc_pr_curves.csv", index=False)

    # Permutation importance on HistGradientBoosting (using balanced subset of test for speed)
    test_pos = np.where(y_test == 1)[0]
    test_neg = rng.choice(np.where(y_test == 0)[0], size=min(20_000, int(np.sum(y_test == 0))), replace=False)
    eval_idx = np.concatenate([test_pos, test_neg])
    perm = permutation_importance(
        hgb,
        X_test.iloc[eval_idx],
        y_test[eval_idx],
        scoring="roc_auc",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    imp_df.to_csv(out_dir / "smart_feature_importance.csv", index=False)

    # Risk-tier calibration on future test set using HistGradientBoosting
    test_scored = pd.DataFrame(
        {
            "model_name": test_df["model_name"],
            "prob": prob_hgb,
            "failed_next_30d": y_test,
        }
    )
    q_bins = pd.qcut(test_scored["prob"], q=[0.0, 0.90, 0.95, 0.98, 0.99, 1.0], duplicates="drop")
    tier_summary = (
        test_scored.groupby(q_bins, observed=False)
        .agg(
            drives=("failed_next_30d", "count"),
            failures=("failed_next_30d", "sum"),
            failure_rate_pct=("failed_next_30d", lambda s: 100.0 * s.mean()),
        )
        .reset_index()
    )
    tier_summary["tier"] = tier_summary.iloc[:, 0].astype(str)
    tier_summary.drop(columns=[tier_summary.columns[0]]).to_csv(
        out_dir / "smart_risk_tiers.csv", index=False
    )

    print("\n=== SMART 30-Day Failure Prediction Metrics (Future Test Cohort: 2023-05-31) ===")
    print(metrics_df.to_string(index=False))
    print("\n=== Top 10 Predictive SMART Features (Permutation ROC-AUC Drop) ===")
    print(imp_df.head(10).to_string(index=False))
    print("\n=== Risk Tier Stratification ===")
    print(tier_summary.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate next-30-day SMART failure predictor.")
    parser.add_argument("--ml-csv", type=Path, default=Path("data/processed/ml_smart_30d.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run_smart_prediction(args.ml_csv, args.out_dir)


if __name__ == "__main__":
    main()
