"""Survival analysis, MLE (Exponential & Weibull), goodness-of-fit, and log-rank tests.

Handles left-truncated, right-censored hard drive lifecycle data (entry age, exit age,
failure indicator) extracted from SQLite via SQL aggregation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats


def prepare_age_intervals(
    df: pd.DataFrame,
    t0: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Convert entry/exit power-on hours to days and apply conditional left-truncation t0.

    Returns (entry_days, exit_days, events, t0_used).
    """
    entry = df["entry_poh"].to_numpy(dtype=np.float64) / 24.0
    exit_ = df["exit_poh"].to_numpy(dtype=np.float64) / 24.0
    events = df["failed"].to_numpy(dtype=np.int64)

    # Half-day continuity correction ensures strictly positive at-risk intervals (exit > entry)
    exit_ = np.maximum(exit_, entry) + 0.5

    if t0 is None:
        # Start KM curve where at least 10% of drives have already entered risk set
        # or at 0 if drives start young (<= 30 days)
        q10 = float(np.quantile(entry, 0.10))
        t0 = 0.0 if q10 <= 30.0 else q10

    # Restrict to intervals overlapping (t0, inf)
    mask = exit_ > t0
    entry = np.maximum(entry[mask], t0)
    exit_ = exit_[mask]
    events = events[mask]
    return entry, exit_, events, float(t0)


def kaplan_meier_left_truncated(
    entry: np.ndarray,
    exit_: np.ndarray,
    events: np.ndarray,
    t0: float = 0.0,
) -> pd.DataFrame:
    """Compute Kaplan-Meier survival curve with Greenwood SE for left-truncated data.

    At each distinct failure time t_j > t0:
      n_j = #{i : entry_i < t_j <= exit_i}
      d_j = #{i : exit_i == t_j and event_i == 1}
    """
    event_times = np.sort(np.unique(exit_[events == 1]))
    event_times = event_times[event_times > t0]

    # Sort entry and exit arrays to compute risk set sizes efficiently in O((N + M) log N)
    entry_sorted = np.sort(entry)
    exit_sorted = np.sort(exit_)
    n_total = len(entry)

    # Count exact failures at each event_time via sorted search
    fail_times_sorted = np.sort(exit_[events == 1])

    rows = [{"time_days": t0, "n_at_risk": int(np.sum(entry <= t0)), "n_events": 0,
             "survival": 1.0, "std_err": 0.0, "ci_lower": 1.0, "ci_upper": 1.0,
             "cum_hazard": 0.0}]

    surv = 1.0
    greenwood_sum = 0.0
    cum_haz = 0.0

    for t in event_times:
        # Entered strictly before t: entry < t
        n_entered = int(np.searchsorted(entry_sorted, t, side="left"))
        # Exited strictly before t: exit < t
        n_exited_before = int(np.searchsorted(exit_sorted, t, side="left"))
        n_risk = n_entered - n_exited_before
        if n_risk <= 0:
            continue

        left = int(np.searchsorted(fail_times_sorted, t, side="left"))
        right = int(np.searchsorted(fail_times_sorted, t, side="right"))
        d = right - left
        if d <= 0:
            continue

        surv *= 1.0 - d / n_risk
        cum_haz += d / n_risk
        if n_risk > d:
            greenwood_sum += d / (n_risk * (n_risk - d))

        se = surv * np.sqrt(greenwood_sum)
        # Log-log transformed 95% CI (stays in [0, 1])
        if 0.0 < surv < 1.0 and greenwood_sum > 0:
            se_loglog = np.sqrt(greenwood_sum) / abs(np.log(surv))
            z = 1.959963984540054
            exponent_low = np.exp(z * se_loglog)
            exponent_high = np.exp(-z * se_loglog)
            ci_low = float(surv ** exponent_low)
            ci_high = float(surv ** exponent_high)
        else:
            ci_low = max(0.0, surv - 1.96 * se)
            ci_high = min(1.0, surv + 1.96 * se)

        rows.append(
            {
                "time_days": float(t),
                "n_at_risk": n_risk,
                "n_events": d,
                "survival": float(surv),
                "std_err": float(se),
                "ci_lower": ci_low,
                "ci_upper": ci_high,
                "cum_hazard": float(cum_haz),
            }
        )

    return pd.DataFrame(rows)


def fit_exponential_mle(
    entry: np.ndarray,
    exit_: np.ndarray,
    events: np.ndarray,
) -> dict[str, float]:
    """Exact MLE for Exponential(rate=lambda) under left truncation and right censoring.

    log L(lambda) = sum(events) * ln(lambda) - lambda * sum(exit - entry)
    """
    total_events = float(np.sum(events))
    total_exposure = float(np.sum(exit_ - entry))
    if total_events <= 0 or total_exposure <= 0:
        raise ValueError("Need at least one event and positive exposure time.")

    rate = total_events / total_exposure
    scale = 1.0 / rate
    loglik = total_events * np.log(rate) - rate * total_exposure
    se_rate = np.sqrt(total_events) / total_exposure
    aic = 2.0 * 1 - 2.0 * loglik
    bic = np.log(len(entry)) * 1 - 2.0 * loglik

    return {
        "rate_per_day": float(rate),
        "scale_days": float(scale),
        "se_rate": float(se_rate),
        "afr_mle_pct": float(rate * 365.0 * 100.0),
        "loglik": float(loglik),
        "aic": float(aic),
        "bic": float(bic),
    }


def fit_weibull_mle(
    entry: np.ndarray,
    exit_: np.ndarray,
    events: np.ndarray,
) -> dict[str, float]:
    """MLE for Weibull(shape=k, scale=lambda) under left truncation and right censoring.

    S(t) = exp(-(t / lambda)^k), H(t) = (t / lambda)^k, h(t) = (k/lambda)*(t/lambda)^(k-1).
    Conditional log-likelihood:
      ll(k, lam) = sum(d_i * [ln k - k ln lam + (k-1) ln exit_i]) - sum((exit_i^k - entry_i^k) / lam^k)
    """
    d_sum = float(np.sum(events))
    if d_sum <= 0:
        raise ValueError("Need at least one failure event to fit Weibull.")

    # Guard against entry == 0 -> log or 0^k edge cases; entry >= 0 is fine for entry^k
    log_exit_events = np.log(exit_[events == 1])
    sum_log_exit_events = float(np.sum(log_exit_events))

    # Scale time by median exit time for numerical stability during optimization
    t_ref = float(np.median(exit_))
    entry_s = entry / t_ref
    exit_s = exit_ / t_ref

    def profile_neg_loglik(log_k: float) -> float:
        k = np.exp(log_k)
        diff_k = np.power(exit_s, k) - np.power(entry_s, k)
        sum_diff_k = float(np.sum(diff_k))
        if sum_diff_k <= 0 or not np.isfinite(sum_diff_k):
            return 1e18
        lam_s_k = sum_diff_k / d_sum
        # Full log-likelihood in original units (invariant to t_ref scaling)
        lam_orig = t_ref * (lam_s_k ** (1.0 / k))
        ll = (
            d_sum * (np.log(k) - k * np.log(lam_orig))
            + (k - 1.0) * sum_log_exit_events
            - d_sum
        )
        return -float(ll)

    res = optimize.minimize_scalar(
        profile_neg_loglik,
        bounds=(np.log(0.1), np.log(15.0)),
        method="bounded",
        options={"xatol": 1e-8},
    )
    k_hat = float(np.exp(res.x))
    diff_k = np.power(exit_s, k_hat) - np.power(entry_s, k_hat)
    lam_hat = float(t_ref * ((np.sum(diff_k) / d_sum) ** (1.0 / k_hat)))
    loglik = float(-res.fun)

    # Observed Fisher Information for (k, lam) via numerical Hessian of full log-likelihood
    def full_neg_loglik(params: np.ndarray) -> float:
        k, lam = params
        if k <= 0 or lam <= 0:
            return 1e18
        diff = np.power(exit_ / lam, k) - np.power(entry / lam, k)
        ll = d_sum * (np.log(k) - k * np.log(lam)) + (k - 1.0) * sum_log_exit_events - float(np.sum(diff))
        return -ll

    eps_k = max(1e-4, k_hat * 1e-4)
    eps_l = max(1e-2, lam_hat * 1e-4)
    # Central finite difference Hessian
    f0 = full_neg_loglik(np.array([k_hat, lam_hat]))
    f_kk = (full_neg_loglik(np.array([k_hat + eps_k, lam_hat])) - 2 * f0 + full_neg_loglik(np.array([k_hat - eps_k, lam_hat]))) / (eps_k ** 2)
    f_ll = (full_neg_loglik(np.array([k_hat, lam_hat + eps_l])) - 2 * f0 + full_neg_loglik(np.array([k_hat, lam_hat - eps_l]))) / (eps_l ** 2)
    f_kl = (
        full_neg_loglik(np.array([k_hat + eps_k, lam_hat + eps_l]))
        - full_neg_loglik(np.array([k_hat + eps_k, lam_hat - eps_l]))
        - full_neg_loglik(np.array([k_hat - eps_k, lam_hat + eps_l]))
        + full_neg_loglik(np.array([k_hat - eps_k, lam_hat - eps_l]))
    ) / (4 * eps_k * eps_l)

    hess = np.array([[f_kk, f_kl], [f_kl, f_ll]])
    try:
        cov = np.linalg.inv(hess)
        se_k = float(np.sqrt(max(0.0, cov[0, 0])))
        se_lam = float(np.sqrt(max(0.0, cov[1, 1])))
    except np.linalg.LinAlgError:
        se_k, se_lam = float("nan"), float("nan")

    aic = 2.0 * 2 - 2.0 * loglik
    bic = np.log(len(entry)) * 2 - 2.0 * loglik

    return {
        "shape_k": k_hat,
        "scale_days": lam_hat,
        "se_k": se_k,
        "se_scale": se_lam,
        "k_ci_low": float(k_hat - 1.96 * se_k) if np.isfinite(se_k) else float("nan"),
        "k_ci_high": float(k_hat + 1.96 * se_k) if np.isfinite(se_k) else float("nan"),
        "loglik": loglik,
        "aic": float(aic),
        "bic": float(bic),
    }


def weibull_survival(t: np.ndarray, k: float, lam: float, t0: float = 0.0) -> np.ndarray:
    """Conditional Weibull survival S(t | T > t0) = exp(-((t/lam)^k - (t0/lam)^k))."""
    return np.exp(-(np.power(t / lam, k) - np.power(t0 / lam, k)))


def weibull_hazard(t: np.ndarray, k: float, lam: float) -> np.ndarray:
    """Instantaneous Weibull hazard rate h(t) = (k/lam) * (t/lam)^(k-1) in failures/day."""
    t_safe = np.maximum(t, 1e-6)
    return (k / lam) * np.power(t_safe / lam, k - 1.0)


def exp_survival(t: np.ndarray, rate: float, t0: float = 0.0) -> np.ndarray:
    """Conditional Exponential survival S(t | T > t0) = exp(-rate * (t - t0))."""
    return np.exp(-rate * (t - t0))


def goodness_of_fit_metrics(
    km_df: pd.DataFrame,
    exp_fit: dict[str, float],
    weib_fit: dict[str, float],
    t0: float,
) -> dict[str, float | str]:
    """Compare Exponential vs Weibull using LRT, AIC, BIC, and empirical KM deviation."""
    lrt_stat = max(0.0, 2.0 * (weib_fit["loglik"] - exp_fit["loglik"]))
    lrt_p = float(stats.chi2.sf(lrt_stat, df=1))

    t_eval = km_df["time_days"].to_numpy(dtype=np.float64)
    s_km = km_df["survival"].to_numpy(dtype=np.float64)
    s_exp = exp_survival(t_eval, exp_fit["rate_per_day"], t0=t0)
    s_weib = weibull_survival(t_eval, weib_fit["shape_k"], weib_fit["scale_days"], t0=t0)

    ks_exp = float(np.max(np.abs(s_km - s_exp)))
    ks_weib = float(np.max(np.abs(s_km - s_weib)))
    rmse_exp = float(np.sqrt(np.mean((s_km - s_exp) ** 2)))
    rmse_weib = float(np.sqrt(np.mean((s_km - s_weib) ** 2)))

    delta_aic = exp_fit["aic"] - weib_fit["aic"]  # > 0 favors Weibull
    delta_bic = exp_fit["bic"] - weib_fit["bic"]  # > 0 favors Weibull

    if lrt_p < 0.05 and delta_aic > 2.0:
        winner = "Weibull"
    elif delta_aic < 0:
        winner = "Exponential"
    else:
        winner = "Exponential (parsimony; k ~ 1)"

    return {
        "lrt_stat": float(lrt_stat),
        "lrt_pvalue": lrt_p,
        "delta_aic_exp_minus_weib": float(delta_aic),
        "delta_bic_exp_minus_weib": float(delta_bic),
        "km_ks_dist_exp": ks_exp,
        "km_ks_dist_weibull": ks_weib,
        "km_rmse_exp": rmse_exp,
        "km_rmse_weibull": rmse_weib,
        "better_model": winner,
    }


def logrank_test_left_truncated(
    entry1: np.ndarray,
    exit1: np.ndarray,
    ev1: np.ndarray,
    entry2: np.ndarray,
    exit2: np.ndarray,
    ev2: np.ndarray,
) -> dict[str, float]:
    """Two-sample log-rank test supporting left-truncated, right-censored risk sets.

    Evaluates over the common age overlap [max(min_entry1, min_entry2), min(max_exit1, max_exit2)]
    so both groups have positive risk sets at compared ages, or over all event times where both
    risk sets are > 0.
    """
    e1_sorted = np.sort(entry1)
    x1_sorted = np.sort(exit1)
    f1_sorted = np.sort(exit1[ev1 == 1])

    e2_sorted = np.sort(entry2)
    x2_sorted = np.sort(exit2)
    f2_sorted = np.sort(exit2[ev2 == 1])

    all_event_times = np.unique(np.concatenate([f1_sorted, f2_sorted]))

    obs1_total = 0.0
    exp1_total = 0.0
    var_total = 0.0
    obs2_total = 0.0
    exp2_total = 0.0
    n_compared_times = 0

    for t in all_event_times:
        n1 = int(np.searchsorted(e1_sorted, t, side="left")) - int(np.searchsorted(x1_sorted, t, side="left"))
        n2 = int(np.searchsorted(e2_sorted, t, side="left")) - int(np.searchsorted(x2_sorted, t, side="left"))
        if n1 <= 0 or n2 <= 0:
            continue

        d1 = int(np.searchsorted(f1_sorted, t, side="right")) - int(np.searchsorted(f1_sorted, t, side="left"))
        d2 = int(np.searchsorted(f2_sorted, t, side="right")) - int(np.searchsorted(f2_sorted, t, side="left"))
        d = d1 + d2
        n = n1 + n2
        if d <= 0 or n <= 1:
            continue

        e1 = n1 * (d / n)
        e2 = n2 * (d / n)
        v = (n1 * n2 * d * (n - d)) / (n * n * (n - 1))

        obs1_total += d1
        exp1_total += e1
        obs2_total += d2
        exp2_total += e2
        var_total += v
        n_compared_times += 1

    chi2 = ((obs1_total - exp1_total) ** 2) / var_total if var_total > 0 else 0.0
    p_val = float(stats.chi2.sf(chi2, df=1))
    return {
        "obs_group1": float(obs1_total),
        "exp_group1": float(exp1_total),
        "obs_group2": float(obs2_total),
        "exp_group2": float(exp2_total),
        "variance": float(var_total),
        "chi2_stat": float(chi2),
        "p_value": p_val,
        "compared_event_times": int(n_compared_times),
    }


def classify_weibull_regime(
    shape_k: float,
    k_ci_low: float,
    k_ci_high: float,
    lrt_pvalue: float,
) -> str:
    """Interpret Weibull shape k in terms of bathtub curve failure physics."""
    if lrt_pvalue >= 0.05:
        return "Constant random hazard (k not sig. != 1; Exponential preferred)"
    if shape_k < 1.0:
        return "Early failures / infant mortality (k < 1, decreasing hazard)"
    return "Wear-out failures (k > 1, increasing hazard)"


def run_analysis(life_csv: Path, summary_csv: Path, out_dir: Path) -> None:
    """Run full survival analysis pipeline across top drive models."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.read_csv(summary_csv)
    life_df = pd.read_csv(life_csv)

    # Select models with >= 30 failures and >= 1,000 drives for statistically robust inference
    eligible = summary_df[(summary_df["failed_drives"] >= 30) & (summary_df["total_drives"] >= 1000)].copy()
    selected_models = eligible["model_name"].head(12).tolist()
    print(f"Analyzing {len(selected_models)} high-volume/hotspot models: {selected_models}")

    model_results: list[dict] = []
    km_curves: dict[str, pd.DataFrame] = {}
    prepared_intervals: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    study_intervals: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for model_name in selected_models:
        sub = life_df[life_df["model_name"] == model_name]
        entry, exit_, events, t0 = prepare_age_intervals(sub)
        km_df = kaplan_meier_left_truncated(entry, exit_, events, t0=t0)
        exp_fit = fit_exponential_mle(entry, exit_, events)
        weib_fit = fit_weibull_mle(entry, exit_, events)
        gof = goodness_of_fit_metrics(km_df, exp_fit, weib_fit, t0=t0)
        regime = classify_weibull_regime(
            weib_fit["shape_k"], weib_fit["k_ci_low"], weib_fit["k_ci_high"], float(gof["lrt_pvalue"])
        )

        # Study-time (Q2 2023 observation window tau in [0, 91] days)
        s_entry = np.zeros(len(sub), dtype=np.float64)
        s_exit = sub["obs_days"].to_numpy(dtype=np.float64)
        s_ev = sub["failed"].to_numpy(dtype=np.int64)
        study_intervals[model_name] = (s_entry, s_exit, s_ev)

        km_df["model_name"] = model_name
        km_df["s_exp"] = exp_survival(km_df["time_days"].to_numpy(), exp_fit["rate_per_day"], t0=t0)
        km_df["s_weibull"] = weibull_survival(
            km_df["time_days"].to_numpy(), weib_fit["shape_k"], weib_fit["scale_days"], t0=t0
        )
        km_curves[model_name] = km_df
        prepared_intervals[model_name] = (entry, exit_, events, t0)

        row_meta = summary_df[summary_df["model_name"] == model_name].iloc[0]
        rec = {
            "model_name": model_name,
            "capacity_tb": float(row_meta["capacity_tb"]),
            "total_drives": int(len(entry)),
            "failed_drives": int(np.sum(events)),
            "censored_drives": int(len(entry) - np.sum(events)),
            "censoring_pct": float(100.0 * (1.0 - np.mean(events))),
            "afr_pct": float(row_meta["afr_pct"]),
            "t0_days": t0,
            "max_age_days": float(np.max(exit_)),
            "median_entry_days": float(np.median(entry)),
            "exp_rate_per_day": exp_fit["rate_per_day"],
            "exp_scale_days": exp_fit["scale_days"],
            "exp_loglik": exp_fit["loglik"],
            "exp_aic": exp_fit["aic"],
            "exp_bic": exp_fit["bic"],
            "weib_shape_k": weib_fit["shape_k"],
            "weib_k_se": weib_fit["se_k"],
            "weib_k_ci_low": weib_fit["k_ci_low"],
            "weib_k_ci_high": weib_fit["k_ci_high"],
            "weib_scale_days": weib_fit["scale_days"],
            "weib_loglik": weib_fit["loglik"],
            "weib_aic": weib_fit["aic"],
            "weib_bic": weib_fit["bic"],
            "failure_regime": regime,
            **gof,
        }
        model_results.append(rec)

    results_df = pd.DataFrame(model_results)
    results_df.to_csv(out_dir / "survival_model_fits.csv", index=False)

    all_km = pd.concat(km_curves.values(), ignore_index=True)
    all_km.to_csv(out_dir / "kaplan_meier_curves.csv", index=False)

    # Pairwise Log-Rank Tests on BOTH age-scale (overlapping POH) and fleet study-time (Q2 91d)
    comparison_pairs = [
        ("ST12000NM0008", "HGST HUH721212ALN604", "12 TB Seagate vs 12 TB HGST (ALN604)"),
        ("ST12000NM001G", "HGST HUH721212ALE604", "12 TB Seagate (001G) vs 12 TB HGST (ALE604)"),
        ("ST14000NM001G", "TOSHIBA MG07ACA14TA", "14 TB Seagate vs 14 TB Toshiba"),
        ("ST8000NM0055", "ST8000DM002", "8 TB Seagate Enterprise vs Desktop"),
        ("ST4000DM000", "TOSHIBA MG07ACA14TA", "Legacy 4 TB Seagate vs 14 TB Toshiba"),
        ("ST16000NM001G", "ST12000NM0008", "16 TB Seagate vs 12 TB Seagate"),
        ("ST14000NM0138", "TOSHIBA MG07ACA14TA", "14 TB Seagate (0138 Hotspot) vs 14 TB Toshiba"),
    ]

    lr_rows = []
    for m1, m2, label in comparison_pairs:
        if m1 in prepared_intervals and m2 in prepared_intervals:
            e1, x1, ev1, _ = prepared_intervals[m1]
            e2, x2, ev2, _ = prepared_intervals[m2]
            lr_age = logrank_test_left_truncated(e1, x1, ev1, e2, x2, ev2)
            lr_rows.append({"scale": "Age (POH)", "comparison": label, "model_1": m1, "model_2": m2, **lr_age})

            se1, sx1, sev1 = study_intervals[m1]
            se2, sx2, sev2 = study_intervals[m2]
            lr_study = logrank_test_left_truncated(se1, sx1, sev1, se2, sx2, sev2)
            lr_rows.append({"scale": "H1 Fleet (181d)", "comparison": label, "model_1": m1, "model_2": m2, **lr_study})

    lr_df = pd.DataFrame(lr_rows)
    lr_df.to_csv(out_dir / "logrank_tests.csv", index=False)

    print("\n=== Survival Model Fits Summary ===")
    cols_show = [
        "model_name", "total_drives", "failed_drives", "afr_pct",
        "weib_shape_k", "weib_scale_days", "lrt_pvalue", "better_model", "failure_regime",
    ]
    print(results_df[cols_show].to_string(index=False))
    print("\n=== Pairwise Log-Rank Tests ===")
    print(lr_df[["scale", "comparison", "obs_group1", "exp_group1", "obs_group2", "exp_group2", "chi2_stat", "p_value"]].to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run survival analysis on Backblaze drive lifecycles.")
    parser.add_argument("--lifecycles", type=Path, default=Path("data/processed/drive_lifecycles.csv"))
    parser.add_argument("--summary", type=Path, default=Path("data/processed/model_summary.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run_analysis(args.lifecycles, args.summary, args.out_dir)


if __name__ == "__main__":
    main()
