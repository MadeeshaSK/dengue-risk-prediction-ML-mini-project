"""Train, tune, evaluate, diagnose, and explain dengue risk prediction models.

Baselines (comparison only, covered in CM4371 lectures):
    0. Naive Persistence      ("next week = same risk as this week")
    1. Logistic Regression    (StandardScaler + OneHotEncoder + L2 Logistic Regression)
    2. Random Forest          (OneHotEncoder + RandomForestClassifier)

Advanced models (unseen ensembles required by assignment guidelines):
    3. LightGBM               (tuned with TimeSeriesSplit CV, native categorical district)
    4. CatBoost               (tuned with chronological TimeSeriesSplit CV, native cat_features)
    5. Stacking Ensemble      (chronological OOF LightGBM + CatBoost + Logistic Regression meta-model)

Evaluation & Diagnostics (aligned with Assignment Guidelines PDF + Lecture 07):
    - Full 12-metric suite on untouched 2025-2026 test set:
      Accuracy, Balanced Accuracy, Precision, Recall, Specificity, F1,
      ROC-AUC, PR-AUC (Average Precision), Log Loss, Brier Score, MCC, Confusion Matrix
    - Threshold tuning strictly on training OOF probabilities (zero test leakage)
    - Model assumption checks:
      * Temporal split / zero data leakage verification
      * Multicollinearity (VIF) check for Logistic Regression
      * Skewness & non-linearity check (Pearson vs Spearman)
      * Probability calibration & district-level error analysis
    - Explainable AI (XAI):
      * Exact TreeSHAP contributions via LightGBM `pred_contrib=True` / CatBoost `ShapValues`
        (no extra SHAP package required)

Outputs:
    models/model.pkl                      Pickled winning model bundle for app.py
    report/metrics_table.csv              Full comparison table
    report/training_summary.txt           Text summary (metrics, params, assumptions, XAI)
    report/07_model_comparison.png        Grouped bar chart across all models
    report/08_roc_pr_curves.png           ROC & Precision-Recall curves
    report/09_confusion_matrices.png      Baseline vs winning model confusion matrices
    report/10_calibration_and_errors.png  Calibration curve & per-district F1
    report/11_xai_shap_summary.png        Global XAI TreeSHAP feature importance & direction
"""

from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

ROOT_DIR = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT_DIR / "data" / "features.csv"
THRESHOLDS_PATH = ROOT_DIR / "models" / "district_thresholds.json"
MODEL_OUTPUT_PATH = ROOT_DIR / "models" / "model.pkl"
REPORT_DIR = ROOT_DIR / "report"

RANDOM_STATE = 42
TARGET_COL = "high_risk_next_week"
CAT_COL = "district"

NUMERIC_COLS = [
    # Current & lagged dengue case history
    "cases",
    "cases_lag_1",
    "cases_lag_2",
    "cases_lag_3",
    "cases_lag_4",
    "cases_roll_mean_4",
    "cases_roll_std_4",
    "cases_roll_max_4",
    "cases_trend_1w",
    "cases_trend_2w",
    "cases_ratio_to_median",
    "cases_ratio_to_threshold",
    # Current, lagged & rolling weather
    "rainfall_mm",
    "rainfall_lag_1",
    "rainfall_lag_2",
    "rainfall_lag_3",
    "rainfall_lag_4",
    "rainfall_roll_sum_4",
    "rain_days",
    "rain_days_lag_2",
    "rain_days_roll_sum_4",
    "temp_mean_c",
    "temp_mean_lag_2",
    "temp_mean_lag_4",
    "temp_mean_roll_4",
    "temp_max_c",
    "temp_min_c",
    "temp_range_c",
    "humidity_pct",
    "humidity_lag_2",
    "humidity_lag_4",
    "humidity_roll_4",
    "wind_max_kmh",
    "wind_roll_4",
    # Cyclical monsoon seasonality
    "month_sin",
    "month_cos",
    "week_sin",
    "week_cos",
    # Training-only district baselines
    "district_train_median",
    "district_train_q75",
]

FEATURE_COLS = [CAT_COL] + NUMERIC_COLS

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9.5,
    }
)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray | None,
    y_pred: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute comprehensive binary classification metrics (12 metrics + confusion counts)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    out: dict[str, float | int] = {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    if y_prob is not None:
        clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
        out["roc_auc"] = round(float(roc_auc_score(y_true, clipped)), 4)
        out["pr_auc"] = round(float(average_precision_score(y_true, clipped)), 4)
        out["log_loss"] = round(float(log_loss(y_true, clipped)), 4)
        out["brier"] = round(float(brier_score_loss(y_true, clipped)), 4)
    else:
        out["roc_auc"] = round(float(roc_auc_score(y_true, y_pred)), 4)
        out["pr_auc"] = round(float(average_precision_score(y_true, y_pred)), 4)
        out["log_loss"] = np.nan
        out["brier"] = np.nan
    return out


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find probability cutoff maximizing F1 on OUT-OF-FOLD training predictions only."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.20, 0.70, 51):
        score = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def make_lgbm_frame(df: pd.DataFrame, districts: list[str]) -> pd.DataFrame:
    """Prepare DataFrame with consistent Categorical dtype for LightGBM."""
    X = df[FEATURE_COLS].copy()
    X[CAT_COL] = pd.Categorical(X[CAT_COL].astype(str), categories=districts)
    return X


def make_cat_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare DataFrame with string categorical dtype for CatBoost / sklearn."""
    X = df[FEATURE_COLS].copy()
    X[CAT_COL] = X[CAT_COL].astype(str)
    return X


def compute_vif_summary(train_df: pd.DataFrame) -> list[tuple[str, float]]:
    """Compute Variance Inflation Factor (VIF) on key numeric predictors for Logistic Regression."""
    vif_cols = [
        "cases",
        "cases_lag_1",
        "cases_lag_2",
        "cases_roll_mean_4",
        "cases_trend_1w",
        "rainfall_mm",
        "rainfall_roll_sum_4",
        "rain_days",
        "temp_mean_c",
        "humidity_pct",
        "wind_max_kmh",
        "month_sin",
        "month_cos",
    ]
    X = train_df[vif_cols].to_numpy(dtype=float)
    X = StandardScaler().fit_transform(X)
    vifs: list[tuple[str, float]] = []
    for i, col in enumerate(vif_cols):
        y_i = X[:, i]
        X_other = np.delete(X, i, axis=1)
        reg = LinearRegression().fit(X_other, y_i)
        r2 = reg.score(X_other, y_i)
        vif = float("inf") if (1.0 - r2) <= 1e-8 else float(1.0 / (1.0 - r2))
        vifs.append((col, vif))
    return sorted(vifs, key=lambda kv: kv[1], reverse=True)


def run_chronological_oof(
    train_df: pd.DataFrame,
    districts: list[str],
    lgbm_params: dict,
    cat_params: dict,
    logreg_c: float,
    n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate strict chronological out-of-fold probabilities for Stacking & threshold tuning."""
    y = train_df[TARGET_COL].to_numpy()
    n = len(train_df)
    oof_mask = np.zeros(n, dtype=bool)
    oof_lgb = np.full(n, np.nan)
    oof_cat = np.full(n, np.nan)
    oof_lr = np.full(n, np.nan)

    X_lgb_all = make_lgbm_frame(train_df, districts)
    X_cat_all = make_cat_frame(train_df)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    for fold, (tr_idx, va_idx) in enumerate(tscv.split(train_df), start=1):
        oof_mask[va_idx] = True

        # Logistic Regression
        pre = ColumnTransformer(
            [
                ("num", StandardScaler(), NUMERIC_COLS),
                ("cat", OneHotEncoder(handle_unknown="ignore"), [CAT_COL]),
            ]
        )
        lr = Pipeline([("pre", pre), ("clf", LogisticRegression(C=logreg_c, max_iter=1000, random_state=RANDOM_STATE))])
        lr.fit(X_cat_all.iloc[tr_idx], y[tr_idx])
        oof_lr[va_idx] = lr.predict_proba(X_cat_all.iloc[va_idx])[:, 1]

        # LightGBM
        lgb = LGBMClassifier(**lgbm_params, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
        lgb.fit(X_lgb_all.iloc[tr_idx], y[tr_idx])
        oof_lgb[va_idx] = lgb.predict_proba(X_lgb_all.iloc[va_idx])[:, 1]

        # CatBoost
        cat = CatBoostClassifier(
            **cat_params,
            cat_features=[CAT_COL],
            random_seed=RANDOM_STATE,
            verbose=0,
            allow_writing_files=False,
        )
        cat.fit(X_cat_all.iloc[tr_idx], y[tr_idx])
        oof_cat[va_idx] = cat.predict_proba(X_cat_all.iloc[va_idx])[:, 1]

        print(f"  OOF fold {fold}/{n_splits} done (val rows: {len(va_idx):,})", flush=True)

    return oof_mask, oof_lr, oof_lgb, oof_cat


def plot_model_comparison(metrics_df: pd.DataFrame) -> None:
    plot_cols = ["f1", "recall", "precision", "roc_auc", "pr_auc", "mcc"]
    labels = ["F1", "Recall", "Precision", "ROC-AUC", "PR-AUC", "MCC"]

    fig, ax = plt.subplots(figsize=(11.2, 5.0))
    n_models = len(metrics_df)
    x = np.arange(len(plot_cols))
    width = 0.82 / n_models

    palette = ["#95a5a6", "#5dade2", "#3498db", "#27ae60", "#e67e22", "#8e44ad"]
    for idx, (_, row) in enumerate(metrics_df.iterrows()):
        vals = [row[c] for c in plot_cols]
        offset = (idx - (n_models - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=row["model"], color=palette[idx % len(palette)])
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", fontsize=6.4, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score on Untouched Test Set (2025–2026)")
    ax.set_title("Model Comparison Across Key Metrics (Baselines vs Advanced Ensembles)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "07_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr_curves(y_test: np.ndarray, prob_map: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.7))

    for name, probs in prob_map.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, linewidth=1.9, label=f"{name} (AUC={auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, linewidth=1.9, label=f"{name} (AP={ap:.3f})")

    axes[0].plot([0, 1], [0, 1], "--", color="gray", linewidth=1.0, label="Random (0.500)")
    axes[0].set_title("ROC Curves (Test Set 2025–2026)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8, frameon=True)

    base_rate = y_test.mean()
    axes[1].axhline(base_rate, linestyle="--", color="gray", linewidth=1.0, label=f"Prevalence ({base_rate:.3f})")
    axes[1].set_title("Precision-Recall Curves (Test Set 2025–2026)", fontweight="bold")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(REPORT_DIR / "08_roc_pr_curves.png")
    plt.close(fig)


def plot_confusion_matrices(
    y_test: np.ndarray,
    baseline_name: str,
    baseline_pred: np.ndarray,
    best_name: str,
    best_pred: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1))
    items = [(baseline_name, baseline_pred, axes[0]), (best_name, best_pred, axes[1])]

    for title, preds, ax in items:
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Low (0)", "Pred High (1)"])
        ax.set_yticklabels(["Actual Low (0)", "Actual High (1)"])
        ax.set_title(title, fontweight="bold", pad=10)
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() * 0.55 else "black"
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=12, fontweight="bold", color=color)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Confusion Matrices on Untouched Test Set (2025–2026)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "09_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def plot_calibration_and_district_errors(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    prob_map: dict[str, np.ndarray],
    best_name: str,
    best_pred: np.ndarray,
) -> pd.DataFrame:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    # Left: Probability calibration curve (reliability diagram)
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Perfectly calibrated")
    for name in ["Logistic Regression (Baseline)", "LightGBM", "CatBoost", "Stacking Ensemble"]:
        if name not in prob_map:
            continue
        frac_pos, mean_pred = calibration_curve(y_test, prob_map[name], n_bins=8, strategy="quantile")
        brier = brier_score_loss(y_test, prob_map[name])
        axes[0].plot(mean_pred, frac_pos, marker="o", linewidth=1.7, label=f"{name} (Brier={brier:.3f})")
    axes[0].set_title("Probability Calibration (Reliability Diagram)", fontweight="bold")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Fraction of High-Risk Weeks")
    axes[0].legend(loc="upper left", fontsize=7.5, frameon=True)

    # Right: Per-district F1 score for best model (shows spatial strengths & weaknesses)
    tmp = test_df[["district"]].copy()
    tmp["y_true"] = y_test
    tmp["y_pred"] = best_pred
    rows = []
    for d, grp in tmp.groupby("district"):
        rows.append(
            {
                "district": d,
                "n_weeks": len(grp),
                "high_risk_weeks": int(grp["y_true"].sum()),
                "f1": float(f1_score(grp["y_true"], grp["y_pred"], zero_division=0)),
                "recall": float(recall_score(grp["y_true"], grp["y_pred"], zero_division=0)),
            }
        )
    dist_df = pd.DataFrame(rows).sort_values("f1", ascending=True)
    colors = ["#27ae60" if v >= 0.70 else "#e67e22" if v >= 0.50 else "#c0392b" for v in dist_df["f1"]]
    axes[1].barh(dist_df["district"], dist_df["f1"], color=colors, height=0.72)
    axes[1].axvline(dist_df["f1"].mean(), color="#2c3e50", linestyle="--", linewidth=1.2, label=f"Mean F1={dist_df['f1'].mean():.2f}")
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("F1 Score on Test Set (2025–2026)")
    axes[1].set_title(f"Per-District F1: {best_name}", fontweight="bold")
    axes[1].tick_params(axis="y", labelsize=7.5)
    axes[1].grid(axis="y", visible=False)
    axes[1].legend(loc="lower right", fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(REPORT_DIR / "10_calibration_and_errors.png")
    plt.close(fig)
    return dist_df.sort_values("f1", ascending=False)


def plot_xai_shap_summary(
    shap_values: np.ndarray,
    feature_names: list[str],
    model_label: str,
) -> pd.DataFrame:
    """Plot global mean |SHAP| bar chart using exact TreeSHAP values (no extra library)."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    imp_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    top = imp_df.head(15).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    bars = ax.barh(top["feature"], top["mean_abs_shap"], color="#3478a8", height=0.72)
    for bar, val in zip(bars, top["mean_abs_shap"]):
        ax.text(val + top["mean_abs_shap"].max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, top["mean_abs_shap"].max() * 1.16)
    ax.set_xlabel("Mean |TreeSHAP Contribution| (log-odds impact on High-risk prediction)")
    ax.set_title(f"Explainable AI (TreeSHAP): Top 15 Features — {model_label}", fontsize=12, fontweight="bold", pad=10)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "11_xai_shap_summary.png")
    plt.close(fig)
    return imp_df


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FEATURES_PATH)
    district_thresholds = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))

    # CRITICAL: Sort chronologically BEFORE TimeSeriesSplit so folds never peek into the future!
    train_df = df[df["split"] == "train"].sort_values(["start_date", "district"]).reset_index(drop=True)
    test_df = df[df["split"] == "test"].sort_values(["start_date", "district"]).reset_index(drop=True)
    districts = sorted(train_df[CAT_COL].unique().tolist())

    y_train = train_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()

    # Leakage assertion: latest training TARGET week must strictly precede earliest test target week.
    max_train_target = pd.to_datetime(train_df["next_start_date"]).max()
    min_test_target = pd.to_datetime(test_df["next_start_date"]).min()
    assert max_train_target < min_test_target, "DATA LEAKAGE DETECTED in train/test split!"

    print(f"Train rows: {len(train_df):,} (target <= {max_train_target.date()}) | High-risk: {y_train.mean():.1%}", flush=True)
    print(f"Test rows:  {len(test_df):,} (target >= {min_test_target.date()}) | High-risk: {y_test.mean():.1%}", flush=True)

    X_train_cat = make_cat_frame(train_df)
    X_test_cat = make_cat_frame(test_df)
    X_train_lgb = make_lgbm_frame(train_df, districts)
    X_test_lgb = make_lgbm_frame(test_df, districts)

    tscv = TimeSeriesSplit(n_splits=5)

    # -------------------------------------------------------------------------
    # 1. Baseline 0: Naive Persistence ("next week = same risk as this week")
    # -------------------------------------------------------------------------
    print("\n[1/6] Evaluating Naive Persistence baseline ...", flush=True)
    naive_pred = test_df["high_risk_current_week"].to_numpy()
    results = [{"model": "Naive Persistence", **compute_metrics(y_test, None, naive_pred, threshold=1.0)}]

    # -------------------------------------------------------------------------
    # 2. Baseline 1: Logistic Regression (tuned C via TimeSeriesSplit)
    # -------------------------------------------------------------------------
    print("[2/6] Tuning Logistic Regression baseline ...", flush=True)
    lr_pipe = Pipeline(
        [
            (
                "pre",
                ColumnTransformer(
                    [
                        ("num", StandardScaler(), NUMERIC_COLS),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), [CAT_COL]),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    lr_search = RandomizedSearchCV(
        lr_pipe,
        param_distributions={"clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]},
        n_iter=6,
        scoring="roc_auc",
        cv=tscv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    lr_search.fit(X_train_cat, y_train)
    best_lr_c = float(lr_search.best_params_["clf__C"])
    lr_model = lr_search.best_estimator_
    print(f"  Best Logistic Regression C={best_lr_c} (CV ROC-AUC={lr_search.best_score_:.4f})", flush=True)

    # -------------------------------------------------------------------------
    # 3. Baseline 2: Random Forest (comparison only — covered in lectures)
    # -------------------------------------------------------------------------
    print("[3/6] Training Random Forest baseline ...", flush=True)
    rf_model = Pipeline(
        [
            (
                "pre",
                ColumnTransformer(
                    [
                        ("num", "passthrough", NUMERIC_COLS),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), [CAT_COL]),
                    ]
                ),
            ),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_leaf=8,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_model.fit(X_train_cat, y_train)

    # -------------------------------------------------------------------------
    # 4. Advanced 1: LightGBM (tuned via RandomizedSearchCV + TimeSeriesSplit)
    # -------------------------------------------------------------------------
    print("[4/6] Tuning LightGBM with TimeSeriesSplit CV ...", flush=True)
    lgb_param_dist = {
        "n_estimators": [200, 350, 500],
        "learning_rate": [0.02, 0.03, 0.05, 0.08],
        "num_leaves": [15, 23, 31, 47],
        "max_depth": [-1, 5, 7, 9],
        "min_child_samples": [20, 40, 60],
        "subsample": [0.75, 0.85, 1.0],
        "colsample_bytree": [0.70, 0.85, 1.0],
        "reg_alpha": [0.0, 0.5, 2.0],
        "reg_lambda": [0.0, 1.0, 5.0],
    }
    lgb_search = RandomizedSearchCV(
        LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
        param_distributions=lgb_param_dist,
        n_iter=18,
        scoring="roc_auc",
        cv=tscv,
        n_jobs=1,
        random_state=RANDOM_STATE,
    )
    lgb_search.fit(X_train_lgb, y_train)
    best_lgb_params = dict(lgb_search.best_params_)
    lgb_model = lgb_search.best_estimator_
    print(f"  Best LightGBM params: {best_lgb_params} (CV ROC-AUC={lgb_search.best_score_:.4f})", flush=True)

    # -------------------------------------------------------------------------
    # 5. Advanced 2: CatBoost (tuned over curated configs with TimeSeriesSplit)
    # -------------------------------------------------------------------------
    print("[5/6] Tuning CatBoost with TimeSeriesSplit CV ...", flush=True)
    cat_candidates = [
        {"iterations": 400, "learning_rate": 0.03, "depth": 5, "l2_leaf_reg": 5.0},
        {"iterations": 500, "learning_rate": 0.03, "depth": 6, "l2_leaf_reg": 5.0},
        {"iterations": 400, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 8.0},
        {"iterations": 600, "learning_rate": 0.03, "depth": 4, "l2_leaf_reg": 3.0},
    ]
    best_cat_score = -1.0
    best_cat_params = cat_candidates[0]
    for cfg in cat_candidates:
        fold_aucs = []
        for tr_idx, va_idx in tscv.split(train_df):
            m = CatBoostClassifier(
                **cfg,
                cat_features=[CAT_COL],
                random_seed=RANDOM_STATE,
                verbose=0,
                allow_writing_files=False,
            )
            m.fit(X_train_cat.iloc[tr_idx], y_train[tr_idx])
            preds = m.predict_proba(X_train_cat.iloc[va_idx])[:, 1]
            fold_aucs.append(roc_auc_score(y_train[va_idx], preds))
        mean_auc = float(np.mean(fold_aucs))
        print(f"  CatBoost {cfg} -> CV ROC-AUC={mean_auc:.4f}", flush=True)
        if mean_auc > best_cat_score:
            best_cat_score = mean_auc
            best_cat_params = cfg

    cat_model = CatBoostClassifier(
        **best_cat_params,
        cat_features=[CAT_COL],
        random_seed=RANDOM_STATE,
        verbose=0,
        allow_writing_files=False,
    )
    cat_model.fit(X_train_cat, y_train)
    print(f"  Best CatBoost params: {best_cat_params} (CV ROC-AUC={best_cat_score:.4f})", flush=True)

    # -------------------------------------------------------------------------
    # 6. Advanced 3: Chronological OOF Stacking Ensemble (LGBM + CatBoost + LR)
    # -------------------------------------------------------------------------
    print("[6/6] Building chronological OOF Stacking Ensemble & tuning thresholds ...", flush=True)
    oof_mask, oof_lr, oof_lgb, oof_cat = run_chronological_oof(
        train_df, districts, best_lgb_params, best_cat_params, best_lr_c, n_splits=5
    )

    X_meta_oof = np.column_stack([oof_lr[oof_mask], oof_lgb[oof_mask], oof_cat[oof_mask]])
    y_meta_oof = y_train[oof_mask]
    meta_model = LogisticRegression(C=1.0, random_state=RANDOM_STATE)
    meta_model.fit(X_meta_oof, y_meta_oof)
    oof_stack = meta_model.predict_proba(X_meta_oof)[:, 1]
    print(f"  Meta-learner weights [LR, LightGBM, CatBoost]: {np.round(meta_model.coef_[0], 3).tolist()}", flush=True)

    # OOF-optimal F1 thresholds computed strictly from training CV (zero test leakage!)
    t_lr = find_best_f1_threshold(y_meta_oof, oof_lr[oof_mask])
    t_lgb = find_best_f1_threshold(y_meta_oof, oof_lgb[oof_mask])
    t_cat = find_best_f1_threshold(y_meta_oof, oof_cat[oof_mask])
    t_stack = find_best_f1_threshold(y_meta_oof, oof_stack)

    # Evaluate all probability models on the UNTOUCHED 2025-2026 test set
    p_lr = lr_model.predict_proba(X_test_cat)[:, 1]
    p_rf = rf_model.predict_proba(X_test_cat)[:, 1]
    p_lgb = lgb_model.predict_proba(X_test_lgb)[:, 1]
    p_cat = cat_model.predict_proba(X_test_cat)[:, 1]
    X_meta_test = np.column_stack([p_lr, p_lgb, p_cat])
    p_stack = meta_model.predict_proba(X_meta_test)[:, 1]

    prob_map = {
        "Logistic Regression (Baseline)": p_lr,
        "Random Forest (Baseline)": p_rf,
        "LightGBM": p_lgb,
        "CatBoost": p_cat,
        "Stacking Ensemble": p_stack,
    }
    threshold_map = {
        "Logistic Regression (Baseline)": t_lr,
        "Random Forest (Baseline)": 0.50,
        "LightGBM": t_lgb,
        "CatBoost": t_cat,
        "Stacking Ensemble": t_stack,
    }

    pred_map: dict[str, np.ndarray] = {}
    for name, probs in prob_map.items():
        thresh = threshold_map[name]
        preds = (probs >= thresh).astype(int)
        pred_map[name] = preds
        results.append({"model": name, **compute_metrics(y_test, probs, preds, threshold=thresh)})

    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(REPORT_DIR / "metrics_table.csv", index=False)

    # Select the winner on TRAINING data only (lowest out-of-fold log loss).
    # Test-set scores are never used for this choice.
    oof_log_loss = {
        "LightGBM": log_loss(y_meta_oof, oof_lgb[oof_mask]),
        "CatBoost": log_loss(y_meta_oof, oof_cat[oof_mask]),
        "Stacking Ensemble": log_loss(y_meta_oof, oof_stack),
    }
    winner_name = min(oof_log_loss, key=oof_log_loss.get)
    print(f"  OOF log loss (training only): { {k: round(float(v), 4) for k, v in oof_log_loss.items()} }")
    winner_row = metrics_df[metrics_df["model"] == winner_name].iloc[0].to_dict()
    print(f"\nSelected winning advanced model: {winner_name}", flush=True)

    # -------------------------------------------------------------------------
    # Assumption Checks
    # -------------------------------------------------------------------------
    vif_results = compute_vif_summary(train_df)
    cases_skew = float(train_df["cases"].skew())
    pearson_rain = float(train_df["rainfall_lag_4"].corr(train_df["cases"], method="pearson"))
    spearman_rain = float(train_df["rainfall_lag_4"].corr(train_df["cases"], method="spearman"))

    # -------------------------------------------------------------------------
    # Explainable AI (Exact TreeSHAP via CatBoost / LightGBM)
    # -------------------------------------------------------------------------
    test_pool = Pool(X_test_cat, cat_features=[CAT_COL])
    cat_shap = cat_model.get_feature_importance(test_pool, type="ShapValues")[:, :-1]
    lgb_shap = lgb_model.predict(X_test_lgb, pred_contrib=True)[:, :-1]
    if winner_name == "LightGBM":
        xai_shap = lgb_shap
        xai_label = "LightGBM"
    elif winner_name == "CatBoost":
        xai_shap = cat_shap
        xai_label = "CatBoost"
    else:
        xai_shap = 0.5 * (lgb_shap + cat_shap)
        xai_label = "Stacking Ensemble (avg LGBM + CatBoost TreeSHAP)"
    xai_df = plot_xai_shap_summary(xai_shap, FEATURE_COLS, xai_label)

    # Generate evaluation plots
    plot_model_comparison(metrics_df)
    plot_roc_pr_curves(y_test, prob_map)
    plot_confusion_matrices(
        y_test,
        f"Logistic Regression (t={t_lr:.2f})",
        pred_map["Logistic Regression (Baseline)"],
        f"{winner_name} (t={threshold_map[winner_name]:.2f})",
        pred_map[winner_name],
    )
    dist_errors_df = plot_calibration_and_district_errors(
        test_df, y_test, prob_map, winner_name, pred_map[winner_name]
    )

    # Save pickled model bundle for Streamlit app.py
    bundle = {
        "model_name": winner_name,
        "feature_cols": FEATURE_COLS,
        "numeric_cols": NUMERIC_COLS,
        "cat_col": CAT_COL,
        "districts": districts,
        "district_thresholds": district_thresholds,
        "decision_threshold": float(threshold_map[winner_name]),
        "models": {
            "lr": lr_model,
            "lgb": lgb_model,
            "cat": cat_model,
            "meta": meta_model,
        },
        "meta_weights": [float(w) for w in meta_model.coef_[0]],
        "best_params": {
            "logreg_C": best_lr_c,
            "lightgbm": best_lgb_params,
            "catboost": best_cat_params,
        },
        "test_metrics": winner_row,
        "all_metrics": metrics_df.to_dict(orient="records"),
    }
    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_OUTPUT_PATH, "wb") as f:
        pickle.dump(bundle, f)

    # Write clean text summary report
    lines = [
        "=== Model Training & Evaluation Summary (Untouched Test Set: 2025-2026) ===",
        f"Train rows: {len(train_df):,} (target <= {max_train_target.date()}) | High-risk: {y_train.mean():.1%}",
        f"Test rows:  {len(test_df):,} (target >= {min_test_target.date()}) | High-risk: {y_test.mean():.1%}",
        f"Winning advanced model: {winner_name} (saved to models/model.pkl)",
        "",
        "--- Full Metrics Table ---",
        metrics_df.to_string(index=False),
        "",
        "--- Model Selection (lowest out-of-fold log loss, training data only) ---",
        *[f"{name}: {value:.4f}" for name, value in oof_log_loss.items()],
        "",
        "--- Best Hyperparameters (TimeSeriesSplit 5-fold CV) ---",
        f"Logistic Regression: C={best_lr_c} (OOF F1 cutoff={t_lr:.2f})",
        f"LightGBM: {best_lgb_params} (OOF F1 cutoff={t_lgb:.2f})",
        f"CatBoost: {best_cat_params} (OOF F1 cutoff={t_cat:.2f})",
        f"Stacking Meta-Learner weights [LR, LightGBM, CatBoost]: {np.round(meta_model.coef_[0], 3).tolist()} (OOF F1 cutoff={t_stack:.2f})",
        "",
        "--- Model Assumption Checks ---",
        f"1. Temporal leakage check: PASSED (max train target {max_train_target.date()} < min test target {min_test_target.date()}; thresholds & cutoffs fit on train only).",
        f"2. Skewness & non-linearity check: weekly cases skewness={cases_skew:.2f} (strong right skew); rainfall_lag_4 Pearson r={pearson_rain:.3f} vs Spearman rho={spearman_rain:.3f} (non-linear monotonic effect favors tree/boosting models).",
        "3. Multicollinearity check (VIF on key numeric features):",
        *[f"   - {col:22s}: VIF = {vif:,.2f}" for col, vif in vif_results[:8]],
        "   -> Severe multicollinearity (VIF > 10) among case lags violates Logistic Regression's independence-of-predictors assumption, while LightGBM/CatBoost handle correlated features naturally.",
        f"4. Calibration check (Brier score, lower=better): LR={brier_score_loss(y_test, p_lr):.4f}, LGBM={brier_score_loss(y_test, p_lgb):.4f}, CatBoost={brier_score_loss(y_test, p_cat):.4f}, Stack={brier_score_loss(y_test, p_stack):.4f}",
        "",
        f"--- Top 10 XAI TreeSHAP Features ({xai_label}) ---",
        *[f"   {i+1:2d}. {row.feature:26s} mean|SHAP| = {row.mean_abs_shap:.4f}" for i, row in xai_df.head(10).iterrows()],
        "",
        f"--- District-Level Test F1 Summary ({winner_name}) ---",
        f"Mean district F1: {dist_errors_df['f1'].mean():.3f} | Median: {dist_errors_df['f1'].median():.3f}",
        "Top 5 districts:    " + ", ".join(f"{r.district} ({r.f1:.2f})" for r in dist_errors_df.head(5).itertuples()),
        "Bottom 5 districts: " + ", ".join(f"{r.district} ({r.f1:.2f})" for r in dist_errors_df.tail(5).itertuples()),
    ]
    summary_text = "\n".join(lines) + "\n"
    (REPORT_DIR / "training_summary.txt").write_text(summary_text, encoding="utf-8")
    print("\n" + summary_text)


if __name__ == "__main__":
    main()
