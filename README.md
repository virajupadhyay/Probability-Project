# Reliability and Failure Predictor

**Live Dashboard:** https://reliability-and-failure-predictor.reliability-predictor.workers.dev/

End-to-end reliability engineering, survival analysis, and predictive maintenance pipeline built on public **Backblaze Drive Stats** daily snapshots (**H1 2023**: `2023_Q1.zip` + `2023_Q2.zip`, covering `2023-01-01` through `2023-06-30` across 181 daily CSV files, **43,290,148** snapshot rows, **249,120** unique drives, **80** drive models, and **2,318** failure events).

## Project Structure

- `data/raw/` — Two official Backblaze quarterly archives: `2023_Q1.zip` (`782 MB`) and `2023_Q2.zip` (`821 MB`).
- [src/ingest_db.py](src/ingest_db.py) — Memory-bounded chunked ETL (`chunksize=50,000`) streaming daily CSVs directly from all ZIPs in `data/raw/` into a normalized 3-table SQLite database (`models`, `drives`, `daily_snapshots`) with post-load B-tree and partial failure indexes.
- [src/sql_aggregate.py](src/sql_aggregate.py) — SQL aggregation layer building `drive_lifecycles`, `model_summary`, and a leak-free temporal landmark feature table (`ml_smart_30d.csv`, `1,210,305` rows across 5 landmarks) with 14-day SMART lookback windows and 30-day forward failure labels.
- [src/survival_analysis.py](src/survival_analysis.py) — Left-truncated, right-censored Kaplan-Meier estimator (with Greenwood SEs & log-log 95% CIs), Exponential & Weibull profile MLE with Fisher information CIs, nested Likelihood Ratio Tests (LRT), AIC/BIC/KS/RMSE goodness-of-fit comparisons, and pairwise Log-Rank tests on both Power-On Age and H1 Fleet observation scales.
- [src/smart_predictor.py](src/smart_predictor.py) — Stretch goal: Next-30-day SMART failure predictor comparing Logistic Regression (`log1p`-scaled), `HistGradientBoostingClassifier`, and `RandomForestClassifier` on a strictly future holdout cohort (`2023-05-31`).
- [src/generate_plots.py](src/generate_plots.py) — Generates diagnostic plots in `outputs/figures/`.
- [src/app.py](src/app.py) — Localhost interactive web dashboard (`http://127.0.0.1:8050`).
- [outputs/RELIABILITY_REPORT.md](outputs/RELIABILITY_REPORT.md) — Full technical report with theory-vs-experiment analysis and maintenance recommendations.

## Reproducibility

```bash
python3 src/ingest_db.py
python3 src/sql_aggregate.py
python3 src/survival_analysis.py
python3 src/smart_predictor.py
python3 src/generate_plots.py
python3 src/app.py --host 127.0.0.1 --port 8050
```

## Attribution

Data source: **Backblaze Drive Stats** (Q1 & Q2 2023 public datasets, `https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data`).
