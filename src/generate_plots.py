"""Generate publication-quality visualizations for survival analysis and SMART prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from survival_analysis import weibull_hazard


plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
    }
)


def plot_km_vs_parametric(fits_df: pd.DataFrame, km_df: pd.DataFrame, fig_dir: Path) -> None:
    """Plot 6-panel empirical KM curves with 95% CI against Exponential & Weibull MLE."""
    top6 = fits_df.head(6)["model_name"].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=False)
    axes = axes.ravel()

    for ax, model in zip(axes, top6):
        sub_km = km_df[km_df["model_name"] == model]
        meta = fits_df[fits_df["model_name"] == model].iloc[0]

        t = sub_km["time_days"].to_numpy()
        ax.step(t, sub_km["survival"], where="post", color="#1f4e79", lw=2.0, label="Kaplan-Meier (empirical)")
        ax.fill_between(
            t, sub_km["ci_lower"], sub_km["ci_upper"],
            step="post", color="#1f4e79", alpha=0.16, label="KM 95% CI"
        )
        ax.plot(t, sub_km["s_weibull"], color="#d95f02", lw=1.8, ls="-", label="Weibull MLE")
        ax.plot(t, sub_km["s_exp"], color="#1b9e77", lw=1.6, ls="--", label="Exponential MLE")

        p_str = f"{meta['lrt_pvalue']:.2e}" if meta["lrt_pvalue"] < 1e-3 else f"{meta['lrt_pvalue']:.3f}"
        ax.set_title(
            f"{model} ({meta['capacity_tb']:.0f} TB)\n"
            f"n={int(meta['total_drives']):,}, fail={int(meta['failed_drives'])}, "
            f"k={meta['weib_shape_k']:.2f}, LRT p={p_str}",
            fontsize=9.5,
        )
        ax.set_xlabel("Drive Age (Power-On Days)")
        ax.set_ylabel("Conditional Survival S(t | T > t0)")
        ax.ticklabel_format(useOffset=False, style="plain", axis="y")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.98))
    fig.suptitle("Theory vs. Experiment: Kaplan-Meier vs. Exponential & Weibull MLE Survival Curves", fontsize=13, y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "fig1_km_vs_parametric.png", bbox_inches="tight")
    plt.close(fig)


def plot_weibull_shape_and_hazard(fits_df: pd.DataFrame, fig_dir: Path) -> None:
    """Plot Weibull shape k forest plot (bathtub regimes) and instantaneous hazard h(t)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.0))

    # Focus forest plot on models where LRT shows identifiable Weibull shape or clean finite CI
    df_s = fits_df.sort_values("weib_shape_k", ascending=True).reset_index(drop=True)
    y = np.arange(len(df_s))
    colors = [
        "#e66101" if (p < 0.05 and k > 1.0) else ("#5e3c99" if (p < 0.05 and k < 1.0) else "#1b9e77")
        for k, p in zip(df_s["weib_shape_k"], df_s["lrt_pvalue"])
    ]

    ax1.axvspan(0, 1.0, color="#5e3c99", alpha=0.06, label="Early Failures (k < 1)")
    ax1.axvspan(1.0, max(df_s["weib_shape_k"].max(), 6.5) + 1.0, color="#e66101", alpha=0.06, label="Wear-Out (k > 1)")
    ax1.axvline(1.0, color="black", ls="--", lw=1.4, label="Constant Hazard / Exp (k = 1)")

    # Clip CI display at [0, 12] so narrow-window flat likelihoods don't distort axis scale
    xerr_low = np.where(
        np.isfinite(df_s["weib_k_ci_low"]),
        np.clip(df_s["weib_shape_k"] - np.maximum(0.0, df_s["weib_k_ci_low"]), 0, 5.0),
        0.0,
    )
    xerr_high = np.where(
        np.isfinite(df_s["weib_k_ci_high"]),
        np.clip(np.minimum(12.0, df_s["weib_k_ci_high"]) - df_s["weib_shape_k"], 0, 5.0),
        0.0,
    )
    ax1.errorbar(
        df_s["weib_shape_k"], y, xerr=[xerr_low, xerr_high],
        fmt="none", ecolor="#444444", elinewidth=1.3, capsize=3, zorder=2
    )
    ax1.scatter(df_s["weib_shape_k"], y, c=colors, s=65, zorder=3)
    ax1.set_yticks(y)
    labels_y = [
        f"{r['model_name']} ({'Weibull' if r['lrt_pvalue'] < 0.05 else 'Exp n.s.'})"
        for _, r in df_s.iterrows()
    ]
    ax1.set_yticklabels(labels_y, fontsize=8.5)
    ax1.set_xlim(-0.2, min(11.0, max(df_s["weib_shape_k"].max() + 2.5, 8.0)))
    ax1.set_xlabel("Weibull Shape Parameter k (with 95% CI; Exp n.s. = LRT p >= 0.05)")
    ax1.set_title("Failure Physics Regime by Drive Model (Weibull Shape k)")
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel 2: Instantaneous Annualized Hazard Rate h(t) for models with significant Weibull wear-out
    weib_sig = fits_df[fits_df["lrt_pvalue"] < 0.05].head(6)
    palette = plt.cm.tab10(np.linspace(0, 0.7, len(weib_sig)))
    for (_, row), col in zip(weib_sig.iterrows(), palette):
        t_grid = np.linspace(max(30.0, row["t0_days"]), row["max_age_days"], 200)
        h_afr = weibull_hazard(t_grid, row["weib_shape_k"], row["weib_scale_days"]) * 365.0 * 100.0
        ax2.plot(
            t_grid / 365.25, h_afr, lw=2.0, color=col,
            label=f"{row['model_name']} (k={row['weib_shape_k']:.2f})"
        )

    ax2.set_xlabel("Drive Age (Power-On Years)")
    ax2.set_ylabel("Instantaneous Annualized Hazard Rate (%/year)")
    ax2.set_title("Weibull Hazard Trajectories (Statistically Significant Wear-Out Models)")
    ax2.legend(loc="upper left", fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_weibull_shape_and_hazard.png", bbox_inches="tight")
    plt.close(fig)


def plot_afr_and_logrank(
    fits_df: pd.DataFrame,
    km_df: pd.DataFrame,
    lr_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    """Plot fleet AFR comparison and head-to-head Log-Rank survival comparisons."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.0))

    df_a = fits_df.sort_values("afr_pct", ascending=True).reset_index(drop=True)
    mfg_color = []
    for m in df_a["model_name"]:
        if m.startswith("ST"):
            mfg_color.append("#d95f02")
        elif m.startswith("HGST"):
            mfg_color.append("#1f78b4")
        else:
            mfg_color.append("#33a02c")

    bars = ax1.barh(np.arange(len(df_a)), df_a["afr_pct"], color=mfg_color, alpha=0.88)
    ax1.set_yticks(np.arange(len(df_a)))
    ax1.set_yticklabels(df_a["model_name"], fontsize=8.5)
    ax1.set_xlabel("Annualized Failure Rate (AFR %)")
    ax1.set_title("Empirical Annualized Failure Rate by Drive Model (H1 2023)")
    for bar, (_, r) in zip(bars, df_a.iterrows()):
        ax1.text(
            bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
            f"{r['afr_pct']:.2f}% ({int(r['failed_drives'])}/{int(r['total_drives']):,})",
            va="center", fontsize=8,
        )
    ax1.set_xlim(0, df_a["afr_pct"].max() * 1.38)

    # Panel 2: Head-to-head 12 TB Seagate vs 12 TB HGST + 14 TB Seagate vs 14 TB Toshiba
    pair_specs = [
        ("ST12000NM0008", "#d95f02", "-", "12 TB Seagate ST12000NM0008"),
        ("HGST HUH721212ALE604", "#1f78b4", "-", "12 TB HGST HUH721212ALE604"),
        ("ST14000NM001G", "#e7298a", "--", "14 TB Seagate ST14000NM001G"),
        ("TOSHIBA MG07ACA14TA", "#33a02c", "--", "14 TB Toshiba MG07ACA14TA"),
    ]
    for model, col, ls, lbl in pair_specs:
        sub = km_df[km_df["model_name"] == model]
        if not sub.empty:
            ax2.step(sub["time_days"] / 365.25, sub["survival"], where="post", color=col, ls=ls, lw=2.0, label=lbl)

    # Annotate Age-scale and Q2 Fleet-scale log-rank p-values
    note_lines = []
    age_lr = lr_df[lr_df["scale"] == "Age (POH)"]
    fleet_lr = lr_df[lr_df["scale"].str.contains("Fleet")]
    for df_sub, tag in [(age_lr, "Age-Scale"), (fleet_lr, "H1 181d Fleet")]:
        for _, r in df_sub.iterrows():
            if "14 TB Seagate" in r["comparison"] or "12 TB Seagate (001G)" in r["comparison"] or "12 TB Seagate vs" in r["comparison"]:
                p_txt = f"{r['p_value']:.2e}" if r["p_value"] < 1e-3 else f"{r['p_value']:.4f}"
                note_lines.append(f"[{tag}] {r['comparison']}: chi2={r['chi2_stat']:.2f}, p={p_txt}")
    if note_lines:
        ax2.text(
            0.03, 0.04, "\n".join(note_lines[:4]),
            transform=ax2.transAxes, fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )

    ax2.set_xlabel("Drive Age (Power-On Years)")
    ax2.set_ylabel("Conditional Survival S(t | T > t0)")
    ax2.set_title("Head-to-Head Survival & Log-Rank Tests (Same Capacity)")
    ax2.legend(loc="lower left", bbox_to_anchor=(0.01, 0.25), fontsize=8.3, frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_model_afr_and_logrank.png", bbox_inches="tight")
    plt.close(fig)


def plot_smart_predictor(
    metrics_df: pd.DataFrame,
    curves_df: pd.DataFrame,
    imp_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    """Plot ROC, Precision-Recall, and SMART permutation feature importance."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5.2))

    colors = {
        "Logistic Regression": "#7570b3",
        "HistGradientBoosting": "#d95f02",
        "Random Forest": "#1b9e77",
        "Random Forest (30:1 subsampled)": "#1b9e77",
    }

    # ROC curves
    roc_df = curves_df[curves_df["curve"] == "ROC"]
    for m_name, grp in roc_df.groupby("model"):
        auc_row = metrics_df[metrics_df["model"].str.startswith(m_name.split()[0])].iloc[0]
        ax1.plot(grp["x"], grp["y"], lw=2.0, color=colors.get(m_name, "#333333"),
                 label=f"{m_name} (AUC={auc_row['roc_auc']:.3f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.set_title("Next-30-Day Failure Prediction: ROC")
    ax1.legend(loc="lower right", fontsize=8.5)

    # PR curves
    pr_df = curves_df[curves_df["curve"] == "PR"]
    base_prev = float(metrics_df["baseline_prevalence"].iloc[0])
    for m_name, grp in pr_df.groupby("model"):
        auc_row = metrics_df[metrics_df["model"].str.startswith(m_name.split()[0])].iloc[0]
        ax2.plot(grp["x"], grp["y"], lw=2.0, color=colors.get(m_name, "#333333"),
                 label=f"{m_name} (AP={auc_row['pr_auc']:.3f})")
    ax2.axhline(base_prev, color="black", ls="--", lw=1.0, label=f"Random Baseline ({base_prev*100:.2f}%)")
    ax2.set_xlabel("Recall (Fraction of Failures Caught)")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve (Future Holdout 2023-05-31)")
    ax2.legend(loc="upper right", fontsize=8.0)

    # Top 10 Feature Importance
    top_imp = imp_df.head(10).iloc[::-1]
    ax3.barh(
        np.arange(len(top_imp)), top_imp["importance_mean"],
        xerr=top_imp["importance_std"], color="#1f78b4", alpha=0.88, capsize=3
    )
    ax3.set_yticks(np.arange(len(top_imp)))
    ax3.set_yticklabels(top_imp["feature"], fontsize=8.5)
    ax3.set_xlabel("Permutation ROC-AUC Drop")
    ax3.set_title("Top 10 Predictive SMART Features")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_smart_predictor_performance.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reliability and ML plots.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fits_df = pd.read_csv(args.out_dir / "survival_model_fits.csv")
    km_df = pd.read_csv(args.out_dir / "kaplan_meier_curves.csv")
    lr_df = pd.read_csv(args.out_dir / "logrank_tests.csv")
    metrics_df = pd.read_csv(args.out_dir / "smart_model_metrics.csv")
    curves_df = pd.read_csv(args.out_dir / "smart_roc_pr_curves.csv")
    imp_df = pd.read_csv(args.out_dir / "smart_feature_importance.csv")

    plot_km_vs_parametric(fits_df, km_df, fig_dir)
    plot_weibull_shape_and_hazard(fits_df, fig_dir)
    plot_afr_and_logrank(fits_df, km_df, lr_df, fig_dir)
    plot_smart_predictor(metrics_df, curves_df, imp_df, fig_dir)
    print(f"All figures saved to {fig_dir}.")


if __name__ == "__main__":
    main()
