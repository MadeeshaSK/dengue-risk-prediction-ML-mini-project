# Sri Lanka Weekly Dengue Risk Prediction

**CM4371 — Machine Learning & Pattern Recognition (Individual Continuous Assessment)**

An end-to-end machine learning project and Streamlit web application (runs locally offline and deployed publicly on Streamlit Community Cloud) that predicts whether each of **Sri Lanka's 25 administrative districts** will experience **HIGH** or **LOW** dengue risk **next week**, using recent weekly dengue case counts, lagged weather data, and seasonal patterns.

---

## Key Links

- **Public GitHub Repository:** https://github.com/MadeeshaSK/dengue-risk-prediction-ML-mini-project
- **Published Dataset (Kaggle):** https://www.kaggle.com/datasets/madeeshask/sri-lanka-weekly-dengue-cases-and-weather
- **Live Deployed App (Streamlit Community Cloud):** https://dengue-risk-prediction-ml-mini-project.streamlit.app/
- **Data Card:** [`DATA_CARD.md`](DATA_CARD.md)
- **Local Deployment:** Runs offline on `http://localhost:8501` via Streamlit (`streamlit run app.py`) using `models/model.pkl`.

---

## Problem & Relevance to Sri Lanka

Dengue fever is a major recurring public health burden across Sri Lanka, driven strongly by monsoon rainfall, humidity, and urban population density. Public Health Inspectors (PHIs) and Medical Officer of Health (MOH) units benefit from **one-week-ahead district risk warnings** so larval source reduction, inspections, and community awareness can be prioritized early.

- **Task:** Binary classification — predict whether *next week's* reported cases in a district will meet or exceed its training-period **75th percentile threshold** (minimum floor: `5` cases; e.g., Colombo `312`, Gampaha `162`, Kandy `125`, Galle `69`, Jaffna `81`).

---

## Dataset Summary

- **File:** `data/sri_lanka_dengue_clean.csv` (**13,774 rows × 17 columns**, **0 missing values**)
- **Coverage:** All **25 administrative districts** of Sri Lanka (`2016-01-02` to `2026-09-06`)
- **Total reported cases:** **694,933** (national peak: `2017-07-15`, `10,590` cases/week)
- **Sources:**
  1. **Weekly dengue cases:** [`thiyangt/denguedatahub`](https://github.com/thiyangt/denguedatahub) (`srilanka_weekly_data.rda`, GPL-3), compiled from **Sri Lanka Ministry of Health — Epidemiology Unit** Weekly Epidemiological Reports (WER).
  2. **Historical daily weather:** [Open-Meteo Historical Weather API](https://archive-api.open-meteo.com/v1/archive) (ERA5 reanalysis, CC BY 4.0) queried for all **25 district capitals** (`Asia/Colombo` timezone).
- **Collection method:** One-time structured programmatic collection (`requests` + `pyreadr`) via `src/collect_data.py` (no HTML/PDF scraping; zero live API calls during training or app inference).
- **Cleaning (`src/preprocess.py`):** Harmonized 26 RDHS areas → 25 districts (merged `Kalmune` into `Ampara`; fixed spelling variants), standardized mixed date formats, and removed **175 corrupted/duplicate rows** (4 duplicate weeks + 3 column-shifted 2026 weeks: `13,949 → 13,774` rows).

Full documentation: [`DATA_CARD.md`](DATA_CARD.md) and [`report/DATA_GUIDE.md`](report/DATA_GUIDE.md).

---

## Repository Structure

```text
dengue-risk-prediction-ML-mini-project/
├── app.py                            # Local Streamlit web app (live prediction + TreeSHAP XAI)
├── requirements.txt                  # Python dependencies
├── README.md                         # Project overview, results, and setup instructions
├── DATA_CARD.md                      # Dataset card (sources, columns, limitations)
├── .gitignore
├── data/
│   ├── sri_lanka_dengue_weather.csv  # Raw combined snapshot (13,949 x 17)
│   └── sri_lanka_dengue_clean.csv    # Cleaned dataset published on Kaggle (13,774 x 17)
├── src/
│   ├── collect_data.py               # One-time data collection & weather aggregation
│   ├── preprocess.py                 # Anomaly cleaning, lag/rolling features, leakage-free split
│   ├── eda.py                        # Exploratory analysis & 6 visualizations
│   └── train.py                      # Baselines vs LightGBM/CatBoost/Stacking, CV tuning, XAI
├── models/
│   ├── model.pkl                     # Trained model bundle (CatBoost winner + comparison models)
│   └── district_thresholds.json      # Training-only 75th percentile risk thresholds (25 districts)
└── report/
    ├── DATA_GUIDE.md                 # Data pipeline & cleaning details
    ├── eda_summary.txt               # Key dataset statistics
    ├── training_summary.txt          # Metrics, best hyperparameters, assumptions, XAI summary
    ├── metrics_table.csv             # Full 6-model x 12-metric test comparison
    └── 01_*.png .. 11_*.png          # EDA, evaluation, calibration, and TreeSHAP charts
```

---

## Setup & Run Instructions (Windows PowerShell)

### 1. Clone and create virtual environment
```powershell
git clone https://github.com/MadeeshaSK/dengue-risk-prediction-ML-mini-project.git
cd dengue-risk-prediction-ML-mini-project
# Requires Python 3.12 or newer
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Streamlit Web App (uses saved `models/model.pkl`)
```powershell
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.
- **Step 1:** Pick any of the 25 districts (or click **Recent Week**, **Peak Outbreak**, or **Quiet Week** to auto-fill real historical weeks).
- **Step 2:** Edit this week's cases, last week's cases, rainfall, temperature, or humidity.
- **Step 3:** View the **HIGH / LOW RISK** prediction, outbreak probability, **live TreeSHAP explanation chart**, and **past-year district trend chart**.
- *(Optional **Advanced settings** expander lets you compare CatBoost vs Stacking, LightGBM, and Logistic Regression live.)*

### 3. Reproduce the Full Pipeline (optional)
```powershell
python src/collect_data.py   # Only needed to re-fetch raw sources (creates data/raw/)
python src/preprocess.py     # Generates data/sri_lanka_dengue_clean.csv & data/features.csv
python src/eda.py            # Generates report/01_*.png .. 06_*.png & eda_summary.txt
python src/train.py          # Trains/tunes all 6 models, saves models/model.pkl & charts 07–11
```

---

## Model Evaluation Results (Untouched Test Set: 2025–2026)

- **Chronological split (zero leakage):** Train `< 2025-01-01` (**11,550** weeks, `25.5%` High Risk) | Test `>= 2025-01-01` (**1,973** weeks, `27.1%` High Risk)
- **Tuning:** 5-fold `TimeSeriesSplit` cross-validation on training data only; probability decision cutoffs tuned on out-of-fold (OOF) training predictions only.
- **Excluded models:** No neural networks, CNNs, RNNs, Transformers, or LLMs were used. Simple models (`Naive Persistence`, `Logistic Regression`, `Random Forest`) are used **strictly as baselines**.

| Model | Cutoff | Acc | Bal Acc | Prec | Recall | Spec | F1 | MCC | ROC-AUC | PR-AUC | Log Loss | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Persistence *(baseline)* | — | 0.847 | 0.810 | 0.714 | 0.729 | 0.892 | 0.721 | 0.616 | 0.810 | 0.593 | — | — |
| Logistic Regression *(baseline)* | 0.43 | 0.849 | 0.791 | 0.746 | 0.667 | 0.916 | 0.704 | 0.605 | 0.901 | 0.795 | 0.367 | 0.109 |
| Random Forest *(baseline)* | 0.50 | 0.852 | 0.788 | 0.766 | 0.650 | 0.926 | 0.703 | 0.609 | 0.907 | 0.803 | 0.337 | 0.105 |
| LightGBM | 0.44 | 0.849 | 0.807 | 0.724 | 0.715 | 0.899 | 0.719 | 0.616 | 0.907 | 0.803 | 0.336 | 0.105 |
| **CatBoost (Winner)** | **0.42** | **0.849** | **0.813** | **0.714** | **0.734** | **0.891** | **0.724** | **0.620** | **0.911** | **0.807** | **0.333** | **0.103** |
| Stacking Ensemble | 0.27 | 0.843 | 0.820 | 0.688 | 0.770 | 0.871 | 0.727 | 0.619 | 0.910 | 0.808 | 0.342 | 0.106 |

### Why CatBoost Was Selected
- Selected by the lowest out-of-fold log loss on training data only (CatBoost `0.277`, Stacking `0.282`, LightGBM `0.283`).
- On the test set it also has the highest **ROC-AUC (`0.911`)** and **MCC (`0.620`)**, best calibration (**Log Loss `0.333`**, **Brier `0.103`**), and native handling of the categorical `district` feature.
- Outperforms Naive Persistence by **+0.101 ROC-AUC** and **+0.214 PR-AUC** (`0.807` vs `0.593`). *(Honest comparison: F1 improves modestly from `0.721` to `0.724`; Stacking reaches the highest Recall `0.770` and F1 `0.727` at cutoff `0.27` with slightly weaker calibration.)*
- Best hyperparameters (`TimeSeriesSplit` 5-fold CV): `iterations=600, learning_rate=0.03, depth=4, l2_leaf_reg=3.0`.

### Model Assumption Checks
1. **Zero temporal leakage:** max training target week (`2024-12-28`) < min test target week (`2025-01-04`); thresholds and cutoffs fit strictly on training data.
2. **Multicollinearity (VIF):** `cases`, `cases_lag_1`, and `cases_trend_1w` have `VIF = ∞` (`cases_roll_mean_4 = 142.25`), violating Logistic Regression's predictor-independence assumption (e.g., on Colombo `2026-08-24`, falling cases caused Logistic Regression to emit a `91.9%` false alarm while CatBoost correctly predicted `16.5% LOW RISK`). Boosting trees handle correlated lags naturally.
3. **Skewness & non-linearity:** Weekly cases are heavily right-skewed (`skew = 8.33`); `rainfall_lag_4` is nearly twice as strong monotonically (`Spearman ρ = 0.254`) as linearly (`Pearson r = 0.134`).
4. **Probability calibration:** CatBoost achieves the lowest Brier Score (`0.103`) and Log Loss (`0.333`).

### Top Explainable AI (TreeSHAP) Drivers — CatBoost
`cases_ratio_to_threshold` (`0.970`), `cases_ratio_to_median` (`0.631`), `cases_trend_1w` (`0.340`), `district_train_q75` (`0.286`), `district_train_median` (`0.230`), and **`rainfall_lag_4` (`0.156`, strongest weather driver)**.

---

## Limitations & Future Work

- Weather uses ERA5 reanalysis point coordinates at each **district capital** rather than population-weighted averages across mountainous or large districts.
- Official weekly case reports are subject to holiday/reporting delays and under-reporting of mild cases.
- Some lag features span a missing or removed week.
- Excludes non-weather drivers such as vector-control campaigns, stagnant-water hotspots, urbanization, population density, and human mobility.
- Low-incidence dry-zone districts have fewer High-risk weeks (Jaffna had `0` High-risk weeks in the 2025–2026 test set).
- **Future improvements:** Add population-normalized incidence rates, MOH-division granularity, multi-week forecast horizons (2–4 weeks ahead), and live weekly Epidemiology Unit PDF verification.

---

## References & Academic Integrity

- Sri Lanka Ministry of Health — Epidemiology Unit, *Weekly Epidemiological Reports (WER)*.
- Talagala, T. S., *denguedatahub* R package (`srilanka_weekly_data.rda`, GPL-3): https://github.com/thiyangt/denguedatahub
- Open-Meteo Historical Weather API (ERA5 reanalysis, CC BY 4.0): https://archive-api.open-meteo.com/v1/archive
- Libraries: `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `catboost`, `streamlit`, `matplotlib`, `requests`, `pyreadr`.
- **AI Assistance Disclosure:** AI coding assistance was used to help draft code scaffolding, Streamlit UI layout, charts, and documentation. All dataset checks, modeling decisions, evaluation results, and final verification were reviewed and performed by the author.
