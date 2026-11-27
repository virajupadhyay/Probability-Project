# Reliability & Failure Predictor: Backblaze H1 2023 Analysis Report

**Data Source:** Backblaze Public Drive Stats (`2023_Q1.zip` + `2023_Q2.zip`, `2023-01-01` to `2023-06-30`)

---

## 1. Data Engineering, DBMS & Chunked Processing

To avoid loading multi-gigabyte uncompressed CSVs into RAM, [ingest_db.py](../src/ingest_db.py) streams all 181 daily CSV files directly from the two compressed ZIP archives in **50,000-row chunks** (898 total chunks) using $O(1)$ hash maps to normalize drive serial numbers (`drive_id`) and model names (`model_id`) on the fly:

- **Ingested Volume:** `43,290,148` daily snapshots across `249,120` drives and `80` models (`2,318` observed failures)
- **Throughput & Memory:** `178,225 rows/sec` average load rate (`291.3s` total including `42.9s` index creation), peak RSS `1,920.3 MB`
- **SQLite Schema:** Normalized `models`, `drives`, and `daily_snapshots` (`4.46 GB` indexed database) with post-load indexes on `(drive_id, obs_date)`, `(obs_date)`, and partial index `WHERE failure = 1`
- **SQL Aggregation ([sql_aggregate.py](../src/sql_aggregate.py)):** Materialized `drive_lifecycles` (`248,706` drives with valid Power-On Hours) and `model_summary` (`79` models) in `98.8s`, plus `1,210,305` temporal landmark rows across 5 cutoffs for 30-day SMART prediction in `51.4s`

---

## 2. Statistical Methodology: Censored & Left-Truncated Survival Analysis

### 2.1 Censoring and Left Truncation
Over `97%` to `99.7%` of drives survive past `2023-06-30` (or exit healthy) and are **right-censored**. In addition, drives enter the H1 2023 snapshot window already having accumulated `entry_poh` Power-On Hours (**left truncation**). Each drive contributes risk only on its observed age interval `(t_entry, t_exit]` (in Power-On Days `= smart_9_raw / 24 + 0.5`), with conditional Kaplan-Meier survival $S(t \mid T > t_0)$ evaluated from the cohort baseline $t_0$.

### 2.2 Exponential vs. Weibull MLE and Goodness of Fit
Under left truncation and right censoring, the conditional log-likelihood is:
$$\ell(\theta) = \sum_{i=1}^n \left[ \delta_i \ln h(t_{\text{exit},i}; \theta) - \big(H(t_{\text{exit},i}; \theta) - H(t_{\text{entry},i}; \theta)\big) \right]$$

- **Exponential($\lambda$):** Constant hazard $h(t) = \lambda$, cumulative hazard $H(t) = \lambda t$, yielding closed-form MLE $\hat{\lambda} = \sum \delta_i / \sum (t_{\text{exit},i} - t_{\text{entry},i})$.
- **Weibull($k, \lambda$):** $S(t) = \exp(-(t/\lambda)^k)$, $h(t) = \frac{k}{\lambda}(t/\lambda)^{k-1}$, optimized via 1D profile likelihood over shape $k$ with observed Fisher information confidence intervals.
- **Model Selection:** Nested Likelihood Ratio Test ($D = 2(\ell_{\text{Weib}} - \ell_{\text{Exp}}) \sim \chi^2_1$ for $H_0: k = 1$), $\Delta\text{AIC}$, $\Delta\text{BIC}$, and empirical KM Kolmogorov-Smirnov / RMSE distance.

---

## 3. Results: Theory vs. Experiment & Weibull Shape Regimes

### 3.1 Model Fits Across Top 12 High-Volume / Hotspot Models

| Model | Capacity (TB) | Drives ($n$) | Failures ($d$) | AFR (%) | Weibull $k$ | Scale $\lambda$ (d) | LRT $p$-value | Selected Model | Physics Regime |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `ST8000NM0055` | 8 | 13,361 | 321 | 4.92% | **4.81** | 3,797 | **9.71e-3** | **Weibull** | **Wear-out ($k > 1$)** |
| `ST4000DM000` | 4 | 17,755 | 326 | 3.79% | 0.10* | — | 0.111 | Exponential | Constant hazard (narrow window) |
| `ST12000NM0008` | 12 | 19,678 | 269 | 2.86% | **3.14** | 3,488 | **1.27e-4** | **Weibull** | **Wear-out ($k > 1$)** |
| `TOSHIBA MG07ACA14TA` | 14 | 37,843 | 233 | 1.29% | **3.45** | 3,622 | **3.82e-22** | **Weibull** | **Wear-out ($k > 1$)** |
| `HGST HUH721212ALN604` | 12 | 10,676 | 238 | 4.63% | **5.54** | 2,722 | **2.59e-6** | **Weibull** | **Wear-out ($k > 1$)** |
| `ST8000DM002` | 8 | 9,220 | 155 | 3.51% | 0.88 | 11,279 | 0.952 | Exponential | Constant hazard ($k$ not sig. $\neq 1$) |
| `ST14000NM001G` | 14 | 10,615 | 86 | 1.64% | **5.05** | 2,189 | **3.09e-9** | **Weibull** | **Wear-out ($k > 1$)** |
| `ST16000NM001G` | 16 | 27,351 | 84 | 0.74% | **2.30** | 5,151 | **8.41e-9** | **Weibull** | **Wear-out ($k > 1$)** |
| `ST12000NM001G` | 12 | 12,139 | 69 | 1.11% | **3.35** | 3,731 | **2.71e-4** | **Weibull** | **Wear-out ($k > 1$)** |
| `HGST HUH721212ALE604` | 12 | 13,084 | 57 | 1.01% | **3.83** | 3,064 | **4.01e-4** | **Weibull** | **Wear-out ($k > 1$)** |
| `ST14000NM0138` | 14 | 1,516 | 60 | **8.21%** | **6.14** | 1,503 | **0.012** | **Weibull** | **Wear-out ($k > 1$, hotspot)** |
| `ST12000NM0007` | 12 | 1,173 | 48 | **7.90%** | 3.60 | 2,584 | 0.098 | Exponential | Constant hazard (hotspot) |

### 3.2 Interpreting the Weibull Shape Parameter ($k$)
- **$k < 1$ (Early Failures / Infant Mortality):** Decreasing hazard with age as defective units fail soon after burn-in. None of the 12 mature cohorts exhibit statistically significant $k < 1$.
- **$k = 1$ (Constant / Random Failures):** Memoryless Poisson process (Exponential). Holds for `ST4000DM000`, `ST8000DM002`, and `ST12000NM0007` where $H_0: k=1$ is not rejected ($p \ge 0.098$).
- **$k > 1$ (Wear-Out Failures):** Accelerating hazard as drives age mechanically. Across **9 of the 12** models (`ST8000NM0055`, `ST12000NM0008`, `TOSHIBA MG07ACA14TA`, `HGST HUH721212ALN604`, `ST14000NM001G`, `ST16000NM001G`, `ST12000NM001G`, `HGST HUH721212ALE604`, `ST14000NM0138`), Weibull fits significantly outperform Exponential ($k \in [2.30, 6.14]$, LRT $p = 0.012$ down to $3.82 \times 10^{-22}$).

![KM vs Parametric Survival](figures/fig1_km_vs_parametric.png)
![Weibull Shape and Hazard](figures/fig2_weibull_shape_and_hazard.png)

---

## 4. Hypothesis Testing: Pairwise Log-Rank Tests

| Comparison | Scale | Observed (G1 vs G2) | Expected (G1 vs G2) | $\chi^2$ | $p$-value | Conclusion |
|---|---|---:|---:|---:|---:|---|
| 14 TB Seagate (`NM001G`) vs 14 TB Toshiba (`MG07`) | Age (POH) | 86 vs 108 | 51.5 vs 142.5 | **32.67** | **1.09e-8** | **Significant** (Toshiba more reliable at equal age) |
| 14 TB Seagate Hotspot (`NM0138`) vs 14 TB Toshiba | Age (POH) | 60 vs 50 | 11.4 vs 98.6 | **232.94** | **1.36e-52** | **Extreme difference** (`NM0138` fails ~10x faster) |
| 8 TB Seagate Enterprise (`NM0055`) vs Desktop (`DM002`) | Age (POH) | 78 vs 85 | 58.3 vs 104.7 | **18.99** | **1.31e-5** | **Significant difference** |
| 12 TB Seagate (`NM0008`) vs 12 TB HGST (`ALN604`) | Age (POH) | 63 vs 18 | 56.1 vs 24.9 | **3.86** | **0.049** | **Significant difference** |
| 12 TB Seagate (`NM001G`) vs 12 TB HGST (`ALE604`) | Age (POH) | 62 vs 57 | 65.7 vs 53.3 | 0.60 | 0.438 | No significant difference |
| Legacy 4 TB Seagate vs 14 TB Toshiba | H1 Fleet (181d) | 337 vs 242 | 186.2 vs 392.8 | **180.07** | **4.67e-41** | **Significant fleet difference** (4 TB AFR 3.79% vs 1.29%) |
| 16 TB Seagate (`NM001G`) vs 12 TB Seagate (`NM0008`) | H1 Fleet (181d) | 84 vs 277 | 193.4 vs 167.6 | **133.54** | **6.89e-31** | **Significant fleet difference** (16 TB AFR 0.74%) |

![AFR and Log-Rank](figures/fig3_model_afr_and_logrank.png)

---

## 5. Stretch Goal: Next-30-Day SMART Failure Prediction

Trained on 4 historical landmarks (`2023-02-01` through `2023-05-01`; `964,612` rows, `1,638` failures = `0.170%`) and evaluated on the strictly future holdout cohort (`2023-05-31` predicting June 2023 failures; `245,693` drives, `327` failures = `0.133%`):

| Classifier | ROC-AUC | PR-AUC (AP) | PR Lift vs Random | Recall @ Top 1% Flagged | Recall @ Top 2% Flagged | Recall @ Top 5% Flagged |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (`log1p`) | 0.872 | **0.203** | **152.7x** | 52.9% (7.04% prec.) | 59.6% | 68.8% |
| **HistGradientBoosting** | **0.902** | 0.182 | 137.0x | **54.1%** (7.20% prec.) | **64.8%** | **70.9%** |
| Random Forest (30:1 subsampled) | 0.900 | 0.183 | 137.3x | 52.9% | 63.3% | 70.3% |

**Risk Tier Stratification (HistGradientBoosting on 2023-05-31 Test Fleet):**
- **Top 1% highest-risk tier (`2,457` drives):** `177` failures (`7.20%` 30-day failure rate — **54x** baseline!)
- **Bottom 90% low-risk tier (`221,123` drives):** `74` failures (`0.033%` 30-day failure rate)

![SMART Predictor Performance](figures/fig4_smart_predictor_performance.png)

---

## 6. Actionable Data Centre Maintenance Recommendations

1. **Immediate Decommission / Hotspot Triage:** Prioritize replacement of **`ST14000NM0138`** (`8.21%` AFR, $k=6.14$, $\chi^2 = 232.94$ vs Toshiba 14 TB) and **`ST12000NM0007`** (`7.90%` AFR), plus aging **`ST8000NM0055`** (`4.92%` AFR, $k=4.81$), **`HGST HUH721212ALN604`** (`4.63%` AFR, $k=5.54$), and legacy **`ST4000DM000`** (`3.79%` AFR).
2. **Age-Based Preventive Replacement for Wear-Out Models ($k > 1$):** Schedule proactive vault drains around **3.0–3.5 power-on years** for `ST14000NM001G` ($k=5.05$) and `HGST HUH721212ALN604` ($k=5.54$), and around **3.5–4.0 years** for `ST12000NM0008` ($k=3.14$).
3. **Procurement Standard:** Favor **`TOSHIBA MG07ACA14TA`** (`1.29%` AFR) for 14 TB capacity (statistically superior to `ST14000NM001G` at equal age, $p = 1.09 \times 10^{-8}$) and **`ST16000NM001G`** (`0.74%` AFR) for 16 TB capacity.
4. **Deploy Tiered SMART Alerting:** Run daily scoring with the **HistGradientBoosting** model (`0.902` ROC-AUC): auto-evacuate Top 1% alerts (`54.1%` failure recall at `7.20%` precision) and schedule Top 5% / rising `smart_5`, `smart_187`, `smart_197`, `smart_198` drives (`70.9%` recall).
