"""Simple, Local Streamlit Web App: Sri Lanka Dengue Risk Predictor.

CM4371 - Machine Learning & Pattern Recognition
Predicts whether a Sri Lankan district will have HIGH or LOW dengue risk next week.
Runs 100% locally offline from `models/model.pkl` (trained CatBoost model).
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
LIVE_APP_URL = "https://dengue-risk-prediction-ml-mini-project.streamlit.app/"

MODEL_OPTIONS = {
    "CatBoost (Best Model)": "cat",
    "Stacking Ensemble": "stack",
    "LightGBM": "lgb",
    "Logistic Regression (Baseline)": "lr",
}

MODEL_KEY_TO_NAME = {
    "cat": "CatBoost",
    "stack": "Stacking Ensemble",
    "lgb": "LightGBM",
    "lr": "Logistic Regression (Baseline)",
}

FRIENDLY_LABELS = {
    "district": "District",
    "cases": "This week's cases",
    "cases_lag_1": "Last week's cases",
    "cases_lag_2": "Cases 2 wks ago",
    "cases_lag_3": "Cases 3 wks ago",
    "cases_lag_4": "Cases 4 wks ago",
    "cases_roll_mean_4": "4-week avg cases",
    "cases_roll_std_4": "Case ups & downs (4 wks)",
    "cases_roll_max_4": "Highest cases (4 wks)",
    "cases_trend_1w": "Change since last week",
    "cases_trend_2w": "Change over 2 weeks",
    "cases_ratio_to_median": "Compared to normal level",
    "cases_ratio_to_threshold": "Compared to warning level",
    "rainfall_mm": "Rainfall (this week)",
    "rainfall_lag_1": "Rainfall (1 wk ago)",
    "rainfall_lag_2": "Rainfall (2 wks ago)",
    "rainfall_lag_3": "Rainfall (3 wks ago)",
    "rainfall_lag_4": "Rainfall (4 wks ago)",
    "rainfall_roll_sum_4": "Total rain (4 wks)",
    "rain_days": "Rainy days (this week)",
    "rain_days_lag_2": "Rainy days (2 wks ago)",
    "rain_days_roll_sum_4": "Total rainy days (4 wks)",
    "temp_mean_c": "Temperature (this week)",
    "temp_mean_lag_2": "Temperature (2 wks ago)",
    "temp_mean_lag_4": "Temperature (4 wks ago)",
    "temp_mean_roll_4": "Avg temperature (4 wks)",
    "temp_max_c": "Max temperature",
    "temp_min_c": "Min temperature",
    "temp_range_c": "Temp swing (max - min)",
    "humidity_pct": "Humidity (this week)",
    "humidity_lag_2": "Humidity (2 wks ago)",
    "humidity_lag_4": "Humidity (4 wks ago)",
    "humidity_roll_4": "Avg humidity (4 wks)",
    "wind_max_kmh": "Wind speed (this week)",
    "wind_roll_4": "Avg wind (4 wks)",
    "month_sin": "Time of year (monsoon)",
    "month_cos": "Time of year (monsoon)",
    "week_sin": "Week of year",
    "week_cos": "Week of year",
    "district_train_median": "District normal cases",
    "district_train_q75": "District warning level",
}


# ---------------------------------------------------------------------------
# Loaders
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
# Helpers (exact feature parity with src/preprocess.py)
# ---------------------------------------------------------------------------
def get_preset_window(history: pd.DataFrame, district: str, preset: str) -> dict[str, Any]:
    d_df = history[history["district"] == district].sort_values("start_date").reset_index(drop=True)
    n = len(d_df)

    if preset == "peak":
        idx = int(d_df.iloc[4:]["cases"].idxmax())
    elif preset == "low":
        cand = d_df.iloc[4:]
        q25 = cand["cases"].quantile(0.25)
        idx = int((cand["cases"] - q25).abs().idxmin())
    else:  # latest
        idx = n - 1

    idx = max(4, min(idx, n - 1))
    win = d_df.iloc[idx - 4 : idx + 1].reset_index(drop=True)
    cur = win.iloc[4]
    return {
        "ref_date": cur["start_date"].date(),
        "cases": [int(win.iloc[4 - k]["cases"]) for k in range(5)],
        "rainfall": [round(float(win.iloc[4 - k]["rainfall_mm"]), 1) for k in range(5)],
        "rain_days": [int(win.iloc[4 - k]["rain_days"]) for k in range(5)],
        "temp_mean": [round(float(win.iloc[4 - k]["temp_mean_c"]), 1) for k in range(5)],
        "temp_max": round(float(cur["temp_max_c"]), 1),
        "temp_min": round(float(cur["temp_min_c"]), 1),
        "humidity": [round(float(win.iloc[4 - k]["humidity_pct"]), 1) for k in range(5)],
        "wind_max": [round(float(win.iloc[4 - k]["wind_max_kmh"]), 1) for k in range(5)],
    }


def build_feature_row(
    district: str,
    ref_date: dt.date,
    cases_hist: list[float],
    rain_hist: list[float],
    rain_days_hist: list[float],
    temp_mean_hist: list[float],
    temp_max_c: float,
    temp_min_c: float,
    humidity_hist: list[float],
    wind_hist: list[float],
    bundle: dict[str, Any],
) -> pd.DataFrame:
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
    models = bundle["models"]
    districts = bundle["districts"]
    feature_cols = bundle["feature_cols"]
    cat_col = bundle["cat_col"]

    X_cat = X_row.copy()
    X_cat[cat_col] = X_cat[cat_col].astype(str)

    X_lgb = X_row.copy()
    X_lgb[cat_col] = pd.Categorical(X_lgb[cat_col].astype(str), categories=districts)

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
    else:
        lr_pipe = models["lr"]
        prob = float(lr_pipe.predict_proba(X_cat)[0, 1])
        pre = lr_pipe.named_steps["pre"]
        clf = lr_pipe.named_steps["clf"]
        x_trans = pre.transform(X_cat)
        if hasattr(x_trans, "toarray"):
            x_trans = x_trans.toarray()
        contrib_all = x_trans[0] * clf.coef_[0]
        n_num = len(bundle["numeric_cols"])
        shap_vals = np.zeros(len(feature_cols), dtype=float)
        shap_vals[0] = float(contrib_all[n_num:].sum())
        shap_vals[1:] = contrib_all[:n_num]
        cutoff = cutoff_lookup.get("Logistic Regression (Baseline)", 0.43)

    return prob, cutoff, np.asarray(shap_vals, dtype=float)


# ---------------------------------------------------------------------------
# Simple, readable charts
# ---------------------------------------------------------------------------
def make_reasons_chart(feature_cols: list[str], shap_vals: np.ndarray, top_n: int = 6) -> plt.Figure:
    """Simple bar chart explaining the top reasons behind THIS prediction."""
    # Group duplicate monsoon labels by keeping the largest absolute entry per label
    best_by_label: dict[str, float] = {}
    for col, sv in zip(feature_cols, shap_vals):
        lbl = FRIENDLY_LABELS.get(col, col)
        if lbl not in best_by_label or abs(float(sv)) > abs(best_by_label[lbl]):
            best_by_label[lbl] = float(sv)

    top = sorted(best_by_label.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n][::-1]
    labels = [t[0] for t in top]
    vals = [t[1] for t in top]
    colors = ["#c0392b" if v > 0 else "#2e86ab" for v in vals]

    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    ax.barh(labels, vals, color=colors, height=0.62)
    ax.axvline(0, color="#2c3e50", linewidth=1.0)
    max_abs = max(max(abs(v) for v in vals), 0.1)
    ax.set_xlim(-max_abs * 1.25, max_abs * 1.25)
    ax.set_title("Why did the model predict this?", fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("← Lowers risk      |      Raises risk →", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def make_past_year_chart(
    history: pd.DataFrame,
    district: str,
    threshold: float,
    entered_date: dt.date,
    entered_cases: int,
) -> plt.Figure:
    d_df = history[history["district"] == district].sort_values("start_date").tail(52)

    fig, ax = plt.subplots(figsize=(6.8, 2.7))
    ax.plot(d_df["start_date"], d_df["cases"], color="#34495e", linewidth=1.6, label="Past weekly cases")
    ax.fill_between(d_df["start_date"], d_df["cases"], color="#5dade2", alpha=0.16)
    ax.axhline(threshold, color="#c0392b", linestyle="--", linewidth=1.4, label=f"Warning level ({int(threshold)})")
    ax.scatter(
        [pd.Timestamp(entered_date)],
        [entered_cases],
        color="#c0392b" if entered_cases >= threshold else "#27ae60",
        s=90,
        zorder=5,
        edgecolor="white",
        linewidth=1.5,
        label=f"Your input ({entered_cases})",
    )
    ax.set_title(f"{district} — Past Year Cases", fontsize=11, fontweight="bold", pad=8)
    ax.set_ylabel("Cases / week")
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
    )

    st.markdown(
        """
        <style>
        .risk-box-high {
            background: #fbeaea;
            border-left: 8px solid #c0392b;
            padding: 1.2rem 1.4rem;
            border-radius: 10px;
            margin-bottom: 0.9rem;
        }
        .risk-box-low {
            background: #eafaf1;
            border-left: 8px solid #27ae60;
            padding: 1.2rem 1.4rem;
            border-radius: 10px;
            margin-bottom: 0.9rem;
        }
        .risk-headline { font-size: 1.65rem; font-weight: 800; margin: 0; }
        .risk-chance { font-size: 1.15rem; font-weight: 600; margin-top: 0.25rem; color: #2c3e50; }
        .risk-advice { font-size: 0.95rem; margin-top: 0.5rem; color: #34495e; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists():
        st.error("Trained model not found. Run `python src/train.py` first.")
        st.stop()
    if not CLEAN_DATA_PATH.exists():
        st.error("Dataset file not found at `data/sri_lanka_dengue_clean.csv`.")
        st.stop()

    bundle = load_model_bundle()
    history = load_clean_history()
    districts = bundle["districts"]

    # Clean, simple title
    st.title("🦟 Sri Lanka Dengue Risk Predictor")
    st.caption(
        "Will next week be **High Risk** or **Low Risk** for dengue? "
        "Pick a district, check the numbers, and read the prediction on the right."
    )

    tab_predict, tab_results, tab_data = st.tabs(
        ["Predict Risk", "Model Results", "About the Data"]
    )

    # =======================================================================
    # TAB 1: Super simple prediction screen
    # =======================================================================
    with tab_predict:
        left, right = st.columns([1.0, 1.25], gap="large")

        with left:
            with st.container(border=True):
                st.subheader("Step 1 — Pick a District")
                district = st.selectbox(
                    "District",
                    options=districts,
                    index=districts.index("Colombo") if "Colombo" in districts else 0,
                    label_visibility="collapsed",
                )
                d_stats = bundle["district_thresholds"][district]
                threshold_cases = int(d_stats["high_risk_threshold"])
                st.caption(
                    f"**{district}** warning level: **{threshold_cases} cases/week** "
                    f"(normal median: {d_stats['train_median']:.0f} cases/week)."
                )

                # One-click real-data examples
                preset_key = f"preset_{district}"
                if preset_key not in st.session_state:
                    st.session_state[preset_key] = "latest"

                b1, b2, b3 = st.columns(3)
                if b1.button("Recent Week", width="stretch", help="Load latest real week (2026)"):
                    st.session_state[preset_key] = "latest"
                if b2.button("Peak Outbreak", width="stretch", help="Load highest real outbreak week"):
                    st.session_state[preset_key] = "peak"
                if b3.button("Quiet Week", width="stretch", help="Load a typical low-risk week"):
                    st.session_state[preset_key] = "low"

                active_preset = st.session_state[preset_key]
                defaults = get_preset_window(history, district, active_preset)
                k = f"{district}_{active_preset}"

            with st.container(border=True):
                st.subheader("Step 2 — Enter This Week's Numbers")
                c1_col, c2_col = st.columns(2)
                cases_now = c1_col.number_input(
                    "Dengue cases this week",
                    min_value=0, max_value=5000, value=defaults["cases"][0], step=1, key=f"{k}_c0",
                )
                cases_prev = c2_col.number_input(
                    "Cases last week",
                    min_value=0, max_value=5000, value=defaults["cases"][1], step=1, key=f"{k}_c1",
                )

                w1_col, w2_col, w3_col = st.columns(3)
                rain_now = w1_col.number_input(
                    "Rainfall (mm)",
                    min_value=0.0, max_value=1000.0, value=defaults["rainfall"][0], step=5.0, key=f"{k}_r0",
                )
                temp_now = w2_col.number_input(
                    "Temp (°C)",
                    min_value=10.0, max_value=40.0, value=defaults["temp_mean"][0], step=0.5, key=f"{k}_t0",
                )
                hum_now = w3_col.number_input(
                    "Humidity (%)",
                    min_value=30.0, max_value=100.0, value=defaults["humidity"][0], step=1.0, key=f"{k}_h0",
                )
                st.caption(f"Auto-filled from real week starting **{defaults['ref_date']}**. Edit any box to test what-if changes.")

            # Everything advanced is cleanly tucked away
            with st.expander("Advanced settings (optional — model & older weeks)"):
                model_label = st.selectbox("Model", options=list(MODEL_OPTIONS.keys()), index=0)
                model_key = MODEL_OPTIONS[model_label]
                cutoff_lookup = {m["model"]: float(m["threshold"]) for m in bundle["all_metrics"]}
                default_cutoff = cutoff_lookup.get(MODEL_KEY_TO_NAME[model_key], float(bundle["decision_threshold"]))
                cutoff = st.slider(
                    "High-Risk cutoff (warn if chance ≥)",
                    min_value=0.10, max_value=0.80, value=round(default_cutoff, 2), step=0.01,
                )
                ref_date = st.date_input("Week start date", value=defaults["ref_date"], key=f"{k}_date")
                rain_days_now = st.slider("Rainy days this week (≥1 mm)", 0, 7, defaults["rain_days"][0], key=f"{k}_rd0")

        # Build exact 41-feature vector (older weeks come automatically from the loaded preset)
        X_row = build_feature_row(
            district=district,
            ref_date=ref_date,
            cases_hist=[cases_now, cases_prev, defaults["cases"][2], defaults["cases"][3], defaults["cases"][4]],
            rain_hist=[rain_now] + defaults["rainfall"][1:],
            rain_days_hist=[rain_days_now] + defaults["rain_days"][1:],
            temp_mean_hist=[temp_now] + defaults["temp_mean"][1:],
            temp_max_c=max(defaults["temp_max"], temp_now),
            temp_min_c=min(defaults["temp_min"], temp_now),
            humidity_hist=[hum_now] + defaults["humidity"][1:],
            wind_hist=defaults["wind_max"],
            bundle=bundle,
        )
        prob, _, shap_vals = predict_and_explain(X_row, model_key, bundle)
        is_high = prob >= cutoff

        with right:
            st.subheader("Step 3 — Next Week's Prediction")
            if is_high:
                st.markdown(
                    f"""
                    <div class="risk-box-high">
                        <div class="risk-headline" style="color:#922b21;">🔴 HIGH RISK next week — {district}</div>
                        <div class="risk-chance">Outbreak probability: {prob:.1%} (warning cutoff: {cutoff:.0%})</div>
                        <div class="risk-advice">
                            Likely to reach or exceed <b>{threshold_cases} cases</b> next week.
                            <b>Action:</b> Inspect breeding sites, clear stagnant water, and alert local MOH/PHI teams.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="risk-box-low">
                        <div class="risk-headline" style="color:#1e8449;">🟢 LOW RISK next week — {district}</div>
                        <div class="risk-chance">Outbreak probability: {prob:.1%} (warning cutoff: {cutoff:.0%})</div>
                        <div class="risk-advice">
                            Expected to stay below <b>{threshold_cases} cases</b> next week.
                            <b>Action:</b> Keep routine weekly monitoring and watch rainfall over the next 2–4 weeks.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            m = next(m for m in bundle["all_metrics"] if m["model"] == MODEL_KEY_TO_NAME[model_key])
            model_acc, model_auc = m["accuracy"], m["roc_auc"]
            st.progress(min(max(prob, 0.0), 1.0))
            st.caption(f"Predicted by **{MODEL_KEY_TO_NAME[model_key]}** (`models/model.pkl`) • {model_acc:.1%} test accuracy • {model_auc:.3f} ROC-AUC")

            st.pyplot(make_reasons_chart(bundle["feature_cols"], shap_vals, top_n=6))
            st.pyplot(make_past_year_chart(history, district, float(threshold_cases), ref_date, int(cases_now)))
            plt.close("all")

    # =======================================================================
    # TAB 2: Model Results & Assumptions (for lecturers / Q&A)
    # =======================================================================
    with tab_results:
        st.subheader("Model Comparison — Untouched 2025–2026 Test Set (1,973 weeks)")
        st.caption("Simple models are baselines only. **CatBoost** was chosen as the best overall model (no neural networks or LLMs).")

        metrics_df = pd.DataFrame(bundle["all_metrics"])
        cols = [
            "model", "threshold", "accuracy", "balanced_accuracy",
            "precision", "recall", "specificity", "f1", "mcc",
            "roc_auc", "pr_auc", "log_loss", "brier",
        ]
        st.dataframe(metrics_df[cols], width="stretch", hide_index=True)

        st.markdown(
            """
            **Quick summary of CatBoost (Winning Model):**
            - **Accuracy:** `84.9%`  |  **Recall:** `73.4%` (catches 392 of 534 real high-risk weeks)  |  **Precision:** `71.4%`
            - **ROC-AUC:** `0.911`  |  **PR-AUC:** `0.807`  |  **Log Loss:** `0.333`  |  **Brier Score:** `0.103` (best calibration)
            - **Assumptions checked:** Zero temporal leakage (train `< 2025`, test `>= 2025`); severe multicollinearity (VIF = ∞ among lagged cases) hurts Logistic Regression but not CatBoost; strong right-skew (`8.33`) and non-linear rainfall effect (`Spearman 0.254` vs `Pearson 0.134`).
            - **Honest note:** CatBoost beats the simple *"same as this week"* rule modestly on F1 (`0.724` vs `0.721`), but ranks outbreak probability **much better** (`ROC-AUC +0.101`, `PR-AUC +0.214`).
            """
        )

        for fname, caption in [
            ("07_model_comparison.png", "All 6 Models Compared"),
            ("08_roc_pr_curves.png", "ROC & Precision-Recall Curves"),
            ("09_confusion_matrices.png", "Confusion Matrices: Logistic Regression vs CatBoost"),
            ("10_calibration_and_errors.png", "Calibration Curve & District-Level F1"),
            ("11_xai_shap_summary.png", "Top 15 Most Important Features (TreeSHAP)"),
        ]:
            p = REPORT_DIR / fname
            if p.exists():
                st.image(str(p), caption=caption, width="stretch")

    # =======================================================================
    # TAB 3: About the Data
    # =======================================================================
    with tab_data:
        st.subheader("Sri Lanka Dengue & Weather Dataset (2016–2026)")
        st.markdown(
            f"""
            - **Published Dataset (Kaggle):** [{KAGGLE_URL}]({KAGGLE_URL})
            - **GitHub Repository:** [{GITHUB_URL}]({GITHUB_URL})
            - **Live Web App (Streamlit Cloud):** [{LIVE_APP_URL}]({LIVE_APP_URL})
            - **Coverage:** All **25 districts**, **13,774 cleaned weekly records**, **0 missing values** (`2016-01-02` to `2026-09-06`)
            - **Sources:**
              1. Weekly dengue cases from [`thiyangt/denguedatahub`](https://github.com/thiyangt/denguedatahub) (GPL-3), compiled from **Sri Lanka Ministry of Health — Epidemiology Unit** Weekly Epidemiological Reports.
              2. Historical daily weather from [Open-Meteo Archive API](https://archive-api.open-meteo.com/v1/archive) (ERA5 reanalysis, CC BY 4.0) for all 25 district capitals.
            - **Cleaning done (`src/preprocess.py`):** Merged `Kalmune` into `Ampara` (26 RDHS areas → 25 districts), standardized mixed dates, removed 4 duplicate weeks and 3 column-shifted 2026 weeks (`13,949 → 13,774` rows).
            - **AI citation:** AI coding assistance was used to help draft code and UI layout; all data checks, model choices, and results were verified by the author.
            """
        )
        for fname, caption in [
            ("01_national_weekly_cases.png", "National Weekly Cases (2016–2026)"),
            ("02_district_burden_all25.png", "Total Cases by District (All 25)"),
            ("03_seasonality_monsoon.png", "Monthly Cases vs Rainfall"),
            ("04_weather_lag_correlation.png", "Lagged Weather Correlation"),
        ]:
            p = REPORT_DIR / fname
            if p.exists():
                st.image(str(p), caption=caption, width="stretch")


if __name__ == "__main__":
    main()
