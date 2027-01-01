"""Local Streamlit Web Application: Sri Lanka Dengue Risk Prediction.

CM4371 - Machine Learning & Pattern Recognition
Predicts whether a Sri Lankan district will experience HIGH or LOW dengue risk next week,
powered by the trained CatBoost model (`models/model.pkl`) with live TreeSHAP explanations.

Runs 100% offline using local repository artifacts:
    - models/model.pkl
    - data/sri_lanka_dengue_clean.csv
    - report/*.png (optional display charts)
"""

from __future__ import annotations

import datetime as dt
import pickle
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from catboost import Pool

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "model.pkl"
CLEAN_DATA_PATH = ROOT_DIR / "data" / "sri_lanka_dengue_clean.csv"
REPORT_DIR = ROOT_DIR / "report"

KAGGLE_URL = "https://www.kaggle.com/datasets/madeeshask/sri-lanka-weekly-dengue-cases-and-weather"
GITHUB_URL = "https://github.com/MadeeshaSK/dengue-risk-prediction-ML-mini-project"

MODEL_DISPLAY_OPTIONS = {
    "CatBoost (Winning Model)": "cat",
    "Stacking Ensemble (LR + LightGBM + CatBoost)": "stack",
    "LightGBM": "lgb",
    "Logistic Regression (Baseline)": "lr",
}

FEATURE_LABELS = {
    "district": "District",
    "cases": "Cases (this week)",
    "cases_lag_1": "Cases (1 wk ago)",
    "cases_lag_2": "Cases (2 wks ago)",
    "cases_lag_3": "Cases (3 wks ago)",
    "cases_lag_4": "Cases (4 wks ago)",
    "cases_roll_mean_4": "4-wk avg cases",
    "cases_roll_std_4": "4-wk case volatility",
    "cases_roll_max_4": "4-wk peak cases",
    "cases_trend_1w": "1-wk case change",
    "cases_trend_2w": "2-wk case change",
    "cases_ratio_to_median": "Cases / district median",
    "cases_ratio_to_threshold": "Cases / risk threshold",
    "rainfall_mm": "Rainfall (this wk, mm)",
    "rainfall_lag_1": "Rainfall (1 wk ago)",
    "rainfall_lag_2": "Rainfall (2 wks ago)",
    "rainfall_lag_3": "Rainfall (3 wks ago)",
    "rainfall_lag_4": "Rainfall (4 wks ago)",
    "rainfall_roll_sum_4": "4-wk total rainfall",
    "rain_days": "Rainy days (this wk)",
    "rain_days_lag_2": "Rainy days (2 wks ago)",
    "rain_days_roll_sum_4": "4-wk rainy days",
    "temp_mean_c": "Mean temp (this wk, °C)",
    "temp_mean_lag_2": "Mean temp (2 wks ago)",
    "temp_mean_lag_4": "Mean temp (4 wks ago)",
    "temp_mean_roll_4": "4-wk mean temp",
    "temp_max_c": "Max temp (this wk, °C)",
    "temp_min_c": "Min temp (this wk, °C)",
    "temp_range_c": "Weekly temp range (°C)",
    "humidity_pct": "Humidity (this wk, %)",
    "humidity_lag_2": "Humidity (2 wks ago)",
    "humidity_lag_4": "Humidity (4 wks ago)",
    "humidity_roll_4": "4-wk avg humidity",
    "wind_max_kmh": "Max wind (this wk, km/h)",
    "wind_roll_4": "4-wk avg max wind",
    "month_sin": "Seasonality (month sin)",
    "month_cos": "Seasonality (month cos)",
    "week_sin": "Seasonality (week sin)",
    "week_cos": "Seasonality (week cos)",
    "district_train_median": "District baseline median",
    "district_train_q75": "District risk threshold",
}


# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model_bundle() -> dict[str, Any]:
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_clean_history() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_DATA_PATH, parse_dates=["start_date", "end_date"])
    return df.sort_values(["district", "start_date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Feature engineering (exact parity with src/preprocess.py)
# ---------------------------------------------------------------------------
def get_district_preset(history: pd.DataFrame, district: str, preset: str) -> dict[str, Any]:
    """Extract a real 5-week historical window (t, t-1, t-2, t-3, t-4) as form defaults."""
    d_df = history[history["district"] == district].sort_values("start_date").reset_index(drop=True)
    n = len(d_df)

    if preset == "Historical Peak Surge (Highest Week)":
        idx = int(d_df.iloc[4:]["cases"].idxmax())
    elif preset == "Typical Low-Risk Week":
        low_candidates = d_df.iloc[4:]
        q25 = low_candidates["cases"].quantile(0.25)
        idx = int((low_candidates["cases"] - q25).abs().idxmin())
    else:  # Latest Recorded Week
        idx = n - 1

    idx = max(4, min(idx, n - 1))
    window = d_df.iloc[idx - 4 : idx + 1].reset_index(drop=True)
    # window.iloc[4] is week t (current), iloc[3] is t-1, ..., iloc[0] is t-4
    cur = window.iloc[4]
    return {
        "ref_date": cur["start_date"].date(),
        "cases": [int(window.iloc[4 - k]["cases"]) for k in range(5)],
        "rainfall": [round(float(window.iloc[4 - k]["rainfall_mm"]), 1) for k in range(5)],
        "rain_days": [int(window.iloc[4 - k]["rain_days"]) for k in range(5)],
        "temp_mean": [round(float(window.iloc[4 - k]["temp_mean_c"]), 1) for k in range(5)],
        "temp_max": round(float(cur["temp_max_c"]), 1),
        "temp_min": round(float(cur["temp_min_c"]), 1),
        "humidity": [round(float(window.iloc[4 - k]["humidity_pct"]), 1) for k in range(5)],
        "wind_max": [round(float(window.iloc[4 - k]["wind_max_kmh"]), 1) for k in range(5)],
    }


def build_feature_row(
    district: str,
    ref_date: dt.date,
    cases_hist: list[float],      # [t, t-1, t-2, t-3, t-4]
    rain_hist: list[float],       # [t, t-1, t-2, t-3, t-4]
    rain_days_hist: list[float],  # [t, t-1, t-2, t-3, t-4]
    temp_mean_hist: list[float],  # [t, t-1, t-2, t-3, t-4]
    temp_max_c: float,
    temp_min_c: float,
    humidity_hist: list[float],   # [t, t-1, t-2, t-3, t-4]
    wind_hist: list[float],       # [t, t-1, t-2, t-3, t-4]
    bundle: dict[str, Any],
) -> pd.DataFrame:
    """Build a single-row DataFrame matching the exact 41 features used in src/train.py."""
    stats = bundle["district_thresholds"][district]
    dist_median = float(stats["train_median"])
    dist_q75 = float(stats["high_risk_threshold"])

    c0, c1, c2, c3, c4 = cases_hist
    c_last4 = np.array([c0, c1, c2, c3], dtype=float)
    r_last4 = np.array(rain_hist[:4], dtype=float)
    rd_last4 = np.array(rain_days_hist[:4], dtype=float)
    tm_last4 = np.array(temp_mean_hist[:4], dtype=float)
    h_last4 = np.array(humidity_hist[:4], dtype=float)
    w_last4 = np.array(wind_hist[:4], dtype=float)

    month = int(ref_date.month)
    iso_week = min(int(ref_date.isocalendar().week), 52)

    row = {
        "district": str(district),
        "cases": float(c0),
        "cases_lag_1": float(c1),
        "cases_lag_2": float(c2),
        "cases_lag_3": float(c3),
        "cases_lag_4": float(c4),
        "cases_roll_mean_4": float(c_last4.mean()),
        "cases_roll_std_4": float(c_last4.std(ddof=1)),
        "cases_roll_max_4": float(c_last4.max()),
        "cases_trend_1w": float(c0 - c1),
        "cases_trend_2w": float(c0 - c2),
        "cases_ratio_to_median": float(c0 / max(dist_median, 1.0)),
        "cases_ratio_to_threshold": float(c0 / max(dist_q75, 1.0)),
        "rainfall_mm": float(rain_hist[0]),
        "rainfall_lag_1": float(rain_hist[1]),
        "rainfall_lag_2": float(rain_hist[2]),
        "rainfall_lag_3": float(rain_hist[3]),
        "rainfall_lag_4": float(rain_hist[4]),
        "rainfall_roll_sum_4": float(r_last4.sum()),
        "rain_days": float(rain_days_hist[0]),
        "rain_days_lag_2": float(rain_days_hist[2]),
        "rain_days_roll_sum_4": float(rd_last4.sum()),
        "temp_mean_c": float(temp_mean_hist[0]),
        "temp_mean_lag_2": float(temp_mean_hist[2]),
        "temp_mean_lag_4": float(temp_mean_hist[4]),
        "temp_mean_roll_4": float(tm_last4.mean()),
        "temp_max_c": float(temp_max_c),
        "temp_min_c": float(temp_min_c),
        "temp_range_c": float(temp_max_c - temp_min_c),
        "humidity_pct": float(humidity_hist[0]),
        "humidity_lag_2": float(humidity_hist[2]),
        "humidity_lag_4": float(humidity_hist[4]),
        "humidity_roll_4": float(h_last4.mean()),
        "wind_max_kmh": float(wind_hist[0]),
        "wind_roll_4": float(w_last4.mean()),
        "month_sin": float(np.sin(2.0 * np.pi * month / 12.0)),
        "month_cos": float(np.cos(2.0 * np.pi * month / 12.0)),
        "week_sin": float(np.sin(2.0 * np.pi * iso_week / 52.0)),
        "week_cos": float(np.cos(2.0 * np.pi * iso_week / 52.0)),
        "district_train_median": dist_median,
        "district_train_q75": dist_q75,
    }
    return pd.DataFrame([row])[bundle["feature_cols"]]


def predict_and_explain(
    X_row: pd.DataFrame,
    model_key: str,
    bundle: dict[str, Any],
) -> tuple[float, float, np.ndarray]:
    """Return (probability, default_cutoff, local_feature_contributions)."""
    models = bundle["models"]
    districts = bundle["districts"]
    feature_cols = bundle["feature_cols"]
    cat_col = bundle["cat_col"]

    X_cat = X_row.copy()
    X_cat[cat_col] = X_cat[cat_col].astype(str)

    X_lgb = X_row.copy()
    X_lgb[cat_col] = pd.Categorical(X_lgb[cat_col].astype(str), categories=districts)

    # Lookup OOF-optimal cutoff saved in all_metrics
    cutoff_lookup = {m["model"]: float(m["threshold"]) for m in bundle["all_metrics"]}

    if model_key == "cat":
        prob = float(models["cat"].predict_proba(X_cat)[0, 1])
        shap_vals = models["cat"].get_feature_importance(
            Pool(X_cat, cat_features=[cat_col]), type="ShapValues"
        )[0, :-1]
        cutoff = cutoff_lookup.get("CatBoost", float(bundle["decision_threshold"]))
    elif model_key == "lgb":
        prob = float(models["lgb"].predict_proba(X_lgb)[0, 1])
        shap_vals = models["lgb"].predict(X_lgb, pred_contrib=True)[0, :-1]
        cutoff = cutoff_lookup.get("LightGBM", 0.44)
    elif model_key == "stack":
        p_lr = float(models["lr"].predict_proba(X_cat)[0, 1])
        p_lgb = float(models["lgb"].predict_proba(X_lgb)[0, 1])
        p_cat = float(models["cat"].predict_proba(X_cat)[0, 1])
        prob = float(models["meta"].predict_proba(np.array([[p_lr, p_lgb, p_cat]]))[0, 1])
        cat_shap = models["cat"].get_feature_importance(
            Pool(X_cat, cat_features=[cat_col]), type="ShapValues"
        )[0, :-1]
        lgb_shap = models["lgb"].predict(X_lgb, pred_contrib=True)[0, :-1]
        shap_vals = 0.5 * (cat_shap + lgb_shap)
        cutoff = cutoff_lookup.get("Stacking Ensemble", 0.27)
    else:  # Logistic Regression baseline
        lr_pipe = models["lr"]
        prob = float(lr_pipe.predict_proba(X_cat)[0, 1])
        pre = lr_pipe.named_steps["pre"]
        clf = lr_pipe.named_steps["clf"]
        x_trans = pre.transform(X_cat)
        if hasattr(x_trans, "toarray"):
            x_trans = x_trans.toarray()
        contrib_all = x_trans[0] * clf.coef_[0]
        # Map numeric contributions back + sum one-hot district contribution into index 0
        n_num = len(bundle["numeric_cols"])
        shap_vals = np.zeros(len(feature_cols), dtype=float)
        shap_vals[0] = float(contrib_all[n_num:].sum())
        shap_vals[1:] = contrib_all[:n_num]
        cutoff = cutoff_lookup.get("Logistic Regression (Baseline)", 0.43)

    return prob, cutoff, np.asarray(shap_vals, dtype=float)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def make_local_shap_figure(
    feature_cols: list[str],
    shap_vals: np.ndarray,
    X_row: pd.DataFrame,
    model_label: str,
    top_n: int = 10,
) -> plt.Figure:
    rows = []
    for col, sv in zip(feature_cols, shap_vals):
        val = X_row.iloc[0][col]
        val_str = str(val) if col == "district" else f"{float(val):.2f}".rstrip("0").rstrip(".")
        nice_name = f"{FEATURE_LABELS.get(col, col)} = {val_str}"
        rows.append((nice_name, float(sv), abs(float(sv))))
    top = sorted(rows, key=lambda r: r[2], reverse=True)[:top_n][::-1]

    labels = [r[0] for r in top]
    vals = [r[1] for r in top]
    colors = ["#c0392b" if v > 0 else "#2e86ab" for v in vals]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bars = ax.barh(labels, vals, color=colors, height=0.68)
    ax.axvline(0, color="#2c3e50", linewidth=1.0)

    max_abs = max(max(abs(v) for v in vals), 0.1)
    ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
    for bar, v in zip(bars, vals):
        offset = max_abs * 0.03 * (1 if v >= 0 else -1)
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}", va="center", ha=ha, fontsize=8)

    ax.set_xlabel("Log-odds contribution  (← lowers risk  |  raises risk →)")
    ax.set_title(f"Top {top_n} Drivers for This Prediction ({model_label})", fontsize=11, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def make_district_trend_figure(
    history: pd.DataFrame,
    district: str,
    threshold: float,
    entered_date: dt.date,
    entered_cases: int,
) -> plt.Figure:
    d_df = history[history["district"] == district].sort_values("start_date").tail(52)

    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    ax.plot(d_df["start_date"], d_df["cases"], color="#34495e", linewidth=1.7, label="Historical weekly cases")
    ax.fill_between(d_df["start_date"], d_df["cases"], color="#5dade2", alpha=0.18)
    ax.axhline(threshold, color="#c0392b", linestyle="--", linewidth=1.5, label=f"High-risk threshold ({int(threshold)})")
    ax.scatter(
        [pd.Timestamp(entered_date)],
        [entered_cases],
        color="#c0392b" if entered_cases >= threshold else "#27ae60",
        s=95,
        zorder=5,
        edgecolor="white",
        linewidth=1.5,
        label=f"Input week ({entered_cases} cases)",
    )
    ax.set_title(f"{district} — Recent 52 Weeks vs. High-Risk Threshold", fontsize=11, fontweight="bold", pad=8)
    ax.set_ylabel("Weekly Dengue Cases")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Sri Lanka Dengue Risk Predictor",
        page_icon="🦟",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Custom lightweight styling
    st.markdown(
        """
        <style>
        .risk-card-high {
            background: linear-gradient(135deg, #fbeaea 0%, #f8d7da 100%);
            border-left: 7px solid #c0392b;
            padding: 1.1rem 1.4rem;
            border-radius: 10px;
            margin-bottom: 0.8rem;
        }
        .risk-card-low {
            background: linear-gradient(135deg, #eafaf1 0%, #d4efdf 100%);
            border-left: 7px solid #27ae60;
            padding: 1.1rem 1.4rem;
            border-radius: 10px;
            margin-bottom: 0.8rem;
        }
        .risk-title { font-size: 1.55rem; font-weight: 700; margin: 0; }
        .risk-sub { font-size: 0.96rem; margin-top: 0.35rem; color: #2c3e50; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists():
        st.error(f"Trained model not found at `{MODEL_PATH}`. Run `python src/train.py` first.")
        st.stop()
    if not CLEAN_DATA_PATH.exists():
        st.error(f"Dataset not found at `{CLEAN_DATA_PATH}`.")
        st.stop()

    bundle = load_model_bundle()
    history = load_clean_history()
    districts = bundle["districts"]
    win_metrics = bundle["test_metrics"]

    # Header & KPI Strip
    st.title("🦟 Sri Lanka Dengue Risk Predictor")
    st.caption(
        "CM4371 Machine Learning & Pattern Recognition  •  Next-week district outbreak early-warning system  "
        "•  Runs 100% locally offline from `models/model.pkl`"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Active Model", bundle["model_name"])
    k2.metric("Test ROC-AUC", f"{win_metrics['roc_auc']:.3f}")
    k3.metric("Test PR-AUC", f"{win_metrics['pr_auc']:.3f}")
    k4.metric("Test Recall", f"{win_metrics['recall']:.1%}")
    k5.metric("Districts Covered", f"{len(districts)} / 25")

    st.divider()

    # -----------------------------------------------------------------------
    # Sidebar: District, Preset & Model Selector
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("Prediction Controls")
        district = st.selectbox(
            "Select District (All 25)",
            options=districts,
            index=districts.index("Colombo") if "Colombo" in districts else 0,
        )
        preset = st.radio(
            "Load Historical Preset",
            options=[
                "Latest Recorded Week (2026)",
                "Historical Peak Surge (Highest Week)",
                "Typical Low-Risk Week",
            ],
            index=0,
            help="Pre-fills inputs with real weekly records from Sri Lanka (2016–2026).",
        )
        model_label = st.selectbox(
            "Model",
            options=list(MODEL_DISPLAY_OPTIONS.keys()),
            index=0,
            help="Compare the winning CatBoost model against LightGBM, Stacking, or the Logistic Regression baseline.",
        )
        model_key = MODEL_DISPLAY_OPTIONS[model_label]

        # Lookup default OOF cutoff for chosen model
        cutoff_lookup = {m["model"]: float(m["threshold"]) for m in bundle["all_metrics"]}
        model_name_map = {
            "cat": "CatBoost",
            "lgb": "LightGBM",
            "stack": "Stacking Ensemble",
            "lr": "Logistic Regression (Baseline)",
        }
        default_cutoff = cutoff_lookup.get(model_name_map[model_key], float(bundle["decision_threshold"]))
        decision_cutoff = st.slider(
            "Decision Threshold (High Risk if prob ≥)",
            min_value=0.10,
            max_value=0.80,
            value=round(float(default_cutoff), 2),
            step=0.01,
            help="Default is chosen strictly on training OOF CV to maximize F1.",
        )
        st.markdown("---")
        d_stats = bundle["district_thresholds"][district]
        st.markdown(f"**{district} Historical Baseline** *(2016–2024 train)*")
        st.write(f"- Median weekly cases: **{d_stats['train_median']:.1f}**")
        st.write(f"- High-risk threshold (75th pct): **{int(d_stats['high_risk_threshold'])}**")
        st.markdown("---")
        st.markdown(f"[Published Dataset (Kaggle)]({KAGGLE_URL})  \n[GitHub Repository]({GITHUB_URL})")

    # -----------------------------------------------------------------------
    # Tabs
    # -----------------------------------------------------------------------
    tab_pred, tab_eval, tab_data = st.tabs(
        ["🔮 Predict Next Week", "📊 Model Evaluation & Assumptions", "🗂️ Data & Methodology"]
    )

    # =======================================================================
    # TAB 1: Live Prediction & XAI Explanation
    # =======================================================================
    with tab_pred:
        defaults = get_district_preset(history, district, preset)
        pk = f"{district}_{preset}"

        left, right = st.columns([1.05, 1.35], gap="large")

        with left:
            st.subheader("Weekly Inputs")
            st.caption("Adjust recent case counts and weather below to forecast **next week's** dengue risk.")

            ref_date = st.date_input(
                "Current Reporting Week Start Date",
                value=defaults["ref_date"],
                key=f"{pk}_date",
            )

            c_col1, c_col2 = st.columns(2)
            c0 = c_col1.number_input("Cases this week (t)", min_value=0, max_value=5000, value=defaults["cases"][0], step=1, key=f"{pk}_c0")
            c1 = c_col2.number_input("Cases 1 week ago (t−1)", min_value=0, max_value=5000, value=defaults["cases"][1], step=1, key=f"{pk}_c1")

            w_col1, w_col2 = st.columns(2)
            r0 = w_col1.number_input("Rainfall this week (mm)", min_value=0.0, max_value=1000.0, value=defaults["rainfall"][0], step=1.0, key=f"{pk}_r0")
            rd0 = w_col2.slider("Rainy days (≥1 mm)", min_value=0, max_value=7, value=defaults["rain_days"][0], key=f"{pk}_rd0")

            t_col1, t_col2 = st.columns(2)
            tm0 = t_col1.number_input("Mean temp (°C)", min_value=10.0, max_value=40.0, value=defaults["temp_mean"][0], step=0.2, key=f"{pk}_tm0")
            h0 = t_col2.number_input("Relative humidity (%)", min_value=30.0, max_value=100.0, value=defaults["humidity"][0], step=0.5, key=f"{pk}_h0")

            with st.expander("Advanced: 2–4 Week History & Extremes (auto-filled from preset)"):
                st.caption("Mosquito breeding & virus incubation lag 2–4 weeks behind weather.")
                a1, a2, a3 = st.columns(3)
                c2 = a1.number_input("Cases t−2", min_value=0, max_value=5000, value=defaults["cases"][2], step=1, key=f"{pk}_c2")
                c3 = a2.number_input("Cases t−3", min_value=0, max_value=5000, value=defaults["cases"][3], step=1, key=f"{pk}_c3")
                c4 = a3.number_input("Cases t−4", min_value=0, max_value=5000, value=defaults["cases"][4], step=1, key=f"{pk}_c4")

                r1, r2, r3, r4 = st.columns(4)
                rain1 = r1.number_input("Rain t−1", min_value=0.0, max_value=1000.0, value=defaults["rainfall"][1], step=1.0, key=f"{pk}_r1")
                rain2 = r2.number_input("Rain t−2", min_value=0.0, max_value=1000.0, value=defaults["rainfall"][2], step=1.0, key=f"{pk}_r2")
                rain3 = r3.number_input("Rain t−3", min_value=0.0, max_value=1000.0, value=defaults["rainfall"][3], step=1.0, key=f"{pk}_r3")
                rain4 = r4.number_input("Rain t−4", min_value=0.0, max_value=1000.0, value=defaults["rainfall"][4], step=1.0, key=f"{pk}_r4")

                d1, d2, d3 = st.columns(3)
                rd1 = d1.slider("Rain days t−1", 0, 7, defaults["rain_days"][1], key=f"{pk}_rd1")
                rd2 = d2.slider("Rain days t−2", 0, 7, defaults["rain_days"][2], key=f"{pk}_rd2")
                rd3 = d3.slider("Rain days t−3", 0, 7, defaults["rain_days"][3], key=f"{pk}_rd3")

                e1, e2 = st.columns(2)
                tmax = e1.number_input("Max temp this wk (°C)", 10.0, 45.0, defaults["temp_max"], 0.2, key=f"{pk}_tmax")
                tmin = e2.number_input("Min temp this wk (°C)", 0.0, 35.0, defaults["temp_min"], 0.2, key=f"{pk}_tmin")

                f1, f2 = st.columns(2)
                tm2 = f1.number_input("Mean temp t−2 (°C)", 10.0, 40.0, defaults["temp_mean"][2], 0.2, key=f"{pk}_tm2")
                tm4 = f2.number_input("Mean temp t−4 (°C)", 10.0, 40.0, defaults["temp_mean"][4], 0.2, key=f"{pk}_tm4")
                h2 = f1.number_input("Humidity t−2 (%)", 30.0, 100.0, defaults["humidity"][2], 0.5, key=f"{pk}_h2")
                h4 = f2.number_input("Humidity t−4 (%)", 30.0, 100.0, defaults["humidity"][4], 0.5, key=f"{pk}_h4")
                w0 = f1.number_input("Max wind this wk (km/h)", 0.0, 100.0, defaults["wind_max"][0], 0.5, key=f"{pk}_w0")
                w_avg_prev = f2.number_input(
                    "Avg max wind t−1..t−3", 0.0, 100.0,
                    round(float(np.mean(defaults["wind_max"][1:4])), 1), 0.5, key=f"{pk}_wp"
                )

        # Build exact feature row and run prediction offline
        X_row = build_feature_row(
            district=district,
            ref_date=ref_date,
            cases_hist=[c0, c1, c2, c3, c4],
            rain_hist=[r0, rain1, rain2, rain3, rain4],
            rain_days_hist=[rd0, rd1, rd2, rd3, defaults["rain_days"][4]],
            temp_mean_hist=[tm0, defaults["temp_mean"][1], tm2, defaults["temp_mean"][3], tm4],
            temp_max_c=max(tmax, tm0),
            temp_min_c=min(tmin, tm0),
            humidity_hist=[h0, defaults["humidity"][1], h2, defaults["humidity"][3], h4],
            wind_hist=[w0, w_avg_prev, w_avg_prev, w_avg_prev, defaults["wind_max"][4]],
            bundle=bundle,
        )
        prob, _, shap_vals = predict_and_explain(X_row, model_key, bundle)
        is_high = prob >= decision_cutoff
        threshold_cases = float(d_stats["high_risk_threshold"])

        with right:
            st.subheader("Next-Week Risk Forecast")
            if is_high:
                st.markdown(
                    f"""
                    <div class="risk-card-high">
                        <div class="risk-title" style="color:#922b21;">⚠️ HIGH RISK — {district}</div>
                        <div class="risk-sub">
                            Predicted probability of exceeding <b>{int(threshold_cases)} cases</b> next week:
                            <b>{prob:.1%}</b> (decision cutoff: {decision_cutoff:.0%}).
                            <br/><b>Recommended action:</b> Intensify MOH/PHI breeding-site inspections,
                            larval source reduction, fogging readiness, and public awareness in high-incidence Grama Niladhari areas.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="risk-card-low">
                        <div class="risk-title" style="color:#1e8449;">✅ LOW RISK — {district}</div>
                        <div class="risk-sub">
                            Predicted probability of exceeding <b>{int(threshold_cases)} cases</b> next week:
                            <b>{prob:.1%}</b> (decision cutoff: {decision_cutoff:.0%}).
                            <br/><b>Recommended action:</b> Maintain routine weekly surveillance, drainage clearing,
                            and monitor rainfall changes over the next 2–4 weeks.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.progress(min(max(prob, 0.0), 1.0), text=f"Outbreak Risk Probability: {prob:.1%}  (Threshold: {decision_cutoff:.0%})")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("This Week vs Threshold", f"{c0} / {int(threshold_cases)}", delta=f"{c0 - int(threshold_cases):+d}")
            m2.metric("1-Week Trend", f"{c0 - c1:+d} cases", delta_color="inverse")
            m3.metric("4-Wk Avg Cases", f"{X_row['cases_roll_mean_4'].iloc[0]:.1f}")
            m4.metric("4-Wk Total Rain", f"{X_row['rainfall_roll_sum_4'].iloc[0]:.1f} mm")

            # Live XAI chart (exact TreeSHAP for CatBoost/LightGBM)
            st.pyplot(make_local_shap_figure(bundle["feature_cols"], shap_vals, X_row, model_name_map[model_key], top_n=10))
            plt.close("all")

            # District 52-week trend context
            st.pyplot(make_district_trend_figure(history, district, threshold_cases, ref_date, int(c0)))
            plt.close("all")

    # =======================================================================
    # TAB 2: Model Evaluation, Assumptions & Justification
    # =======================================================================
    with tab_eval:
        st.subheader("Untouched Test Set Comparison (2025–2026: 1,973 District-Weeks)")
        metrics_df = pd.DataFrame(bundle["all_metrics"])
        display_cols = [
            "model", "threshold", "accuracy", "balanced_accuracy",
            "precision", "recall", "specificity", "f1", "mcc",
            "roc_auc", "pr_auc", "log_loss", "brier",
        ]
        st.dataframe(metrics_df[display_cols], width="stretch", hide_index=True)

        st.markdown(
            """
            **Why CatBoost was selected as the winning model:**
            - Best **ROC-AUC (`0.911`)**, **Log Loss (`0.333`)**, **Brier Score (`0.103`)**, and **MCC (`0.620`)** on untouched future weeks (`2025–2026`).
            - Handles the categorical `district` feature natively and handles correlated lag features without variance inflation issues.
            - Outperforms **Naive Persistence** by **+0.101 ROC-AUC** and **+0.214 PR-AUC** (`0.807` vs `0.593`), providing calibrated probabilities for prioritizing districts. *(Note: On F1 at a single threshold, CatBoost beats Naive Persistence modestly — `0.724` vs `0.721` — while Stacking reaches the highest Recall `0.770` and F1 `0.727` at cutoff `0.27`.)*
            - Simple models (**Logistic Regression**, **Random Forest**) were used strictly as **baselines**. No neural networks or LLMs were used.
            """
        )

        st.markdown("#### Model Assumption Checks")
        st.markdown(
            """
            1. **Zero temporal leakage:** Chronological split (`Train < 2025-01-01`, `Test >= 2025-01-01`). All per-district thresholds and OOF probability cutoffs were computed on training data only.
            2. **Multicollinearity (VIF):** Severe collinearity among lagged case counts (`cases`, `cases_lag_1`, `cases_trend_1w`: `VIF = ∞`; `cases_roll_mean_4`: `VIF = 142.25`) violates Logistic Regression's predictor-independence assumption, while boosting trees handle correlated lags naturally.
            3. **Skewness & non-linearity:** District weekly cases are strongly right-skewed (`skew = 8.33`); `rainfall_lag_4` shows a much stronger monotonic relationship (`Spearman ρ = 0.254`) than linear (`Pearson r = 0.134`).
            4. **Calibration:** CatBoost produces the lowest Brier Score (`0.103`) and Log Loss (`0.333`), meaning its output probabilities closely match observed outbreak frequencies.
            """
        )

        for fname, caption in [
            ("07_model_comparison.png", "Comparison across key metrics (Baselines vs Advanced Ensembles)"),
            ("08_roc_pr_curves.png", "ROC and Precision-Recall Curves (2025–2026 Test Set)"),
            ("09_confusion_matrices.png", "Confusion Matrices: Logistic Regression Baseline vs Winning CatBoost Model"),
            ("10_calibration_and_errors.png", "Probability Calibration Curve and Per-District F1"),
            ("11_xai_shap_summary.png", "Global Explainable AI (TreeSHAP Top 15 Features — CatBoost)"),
        ]:
            img_path = REPORT_DIR / fname
            if img_path.exists():
                st.image(str(img_path), caption=caption, width="stretch")

    # =======================================================================
    # TAB 3: Data, Sources & Limitations
    # =======================================================================
    with tab_data:
        st.subheader("Sri Lankan Dataset Summary (All 25 Districts, 2016–2026)")
        st.markdown(
            f"""
            - **Published Dataset (Kaggle):** [{KAGGLE_URL}]({KAGGLE_URL})
            - **Public GitHub Repository:** [{GITHUB_URL}]({GITHUB_URL})
            - **Sources:**
              1. **Weekly dengue cases:** [`thiyangt/denguedatahub`](https://github.com/thiyangt/denguedatahub) (GPL-3), compiled from **Sri Lanka Ministry of Health — Epidemiology Unit** Weekly Epidemiological Reports (WER).
              2. **Historical daily weather:** [Open-Meteo Historical Weather API](https://archive-api.open-meteo.com/v1/archive) (ERA5 reanalysis, CC BY 4.0) for all **25 district capitals** (`Asia/Colombo` timezone).
            - **Cleaning performed (`src/preprocess.py`):** Harmonized 26 RDHS regions → 25 districts (merged `Kalmune` into `Ampara`), standardized mixed date formats, removed **4 duplicate weeks** and **3 column-shifted 2026 weeks** (`13,949 → 13,774` rows), verified **0 missing values** and complete 7-day weather coverage.
            - **Known limitations:** Point-based weather at district capitals; reporting delays & under-reporting of mild cases; 1 missing upstream week for Puttalam (`2026-02-09`); non-weather factors (vector-control campaigns, urbanization, human mobility) excluded; 0 High-risk test weeks in Jaffna during 2025–2026.
            - **Academic integrity / AI citation:** AI coding assistance was used to help draft boilerplate code, UI styling, and documentation; all data verification, modeling choices, results, and explanations were reviewed and understood by the author.
            """
        )

        for fname, caption in [
            ("01_national_weekly_cases.png", "National Weekly Dengue Trend (2016–2026) with Train/Test Split"),
            ("02_district_burden_all25.png", "Total Dengue Cases Across All 25 Sri Lankan Districts"),
            ("03_seasonality_monsoon.png", "Seasonality: Average Weekly Cases vs Rainfall"),
            ("04_weather_lag_correlation.png", "Lagged Weather Correlation with Weekly Dengue Cases"),
        ]:
            img_path = REPORT_DIR / fname
            if img_path.exists():
                st.image(str(img_path), caption=caption, width="stretch")


if __name__ == "__main__":
    main()
