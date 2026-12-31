"""Exploratory Data Analysis (EDA) for Sri Lanka Weekly Dengue Cases & Weather (2016-2026).

Inputs:
    data/sri_lanka_dengue_clean.csv   (cleaned dataset published on Kaggle)
    data/features.csv                 (ML feature table from src/preprocess.py)

Outputs (saved to report/):
    01_national_weekly_cases.png      Weekly national dengue trend with train/test split
    02_district_burden_all25.png      Total cases across all 25 districts
    03_seasonality_monsoon.png        Monthly average cases vs rainfall (SW & NE monsoons)
    04_weather_lag_correlation.png    Spearman correlation of weather vs cases (lags 0-4 weeks)
    05_class_balance_and_split.png    High vs Low risk balance (Train vs Test)
    06_correlation_heatmap.png        Feature correlation matrix (highlights multicollinearity)
    eda_summary.txt                   Key statistics for the report and presentation slides
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
CLEAN_PATH = ROOT_DIR / "data" / "sri_lanka_dengue_clean.csv"
FEATURES_PATH = ROOT_DIR / "data" / "features.csv"
REPORT_DIR = ROOT_DIR / "report"

SPLIT_DATE = pd.Timestamp("2025-01-01")

# Clean, readable visual defaults
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def plot_national_trend(clean_df: pd.DataFrame) -> tuple[str, int]:
    weekly = clean_df.groupby("start_date", as_index=False)["cases"].sum().sort_values("start_date")
    peak_idx = weekly["cases"].idxmax()
    peak_date = weekly.loc[peak_idx, "start_date"]
    peak_cases = int(weekly.loc[peak_idx, "cases"])

    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.plot(weekly["start_date"], weekly["cases"], color="#c0392b", linewidth=1.3, label="Weekly cases (all 25 districts)")
    ax.fill_between(weekly["start_date"], weekly["cases"], color="#e74c3c", alpha=0.14)
    ax.axvline(SPLIT_DATE, color="#2c3e50", linestyle="--", linewidth=1.6, label="Train / Test split (2025-01-01)")

    ax.annotate(
        f"2017 Peak\n{peak_cases:,} cases\n({peak_date.date()})",
        xy=(peak_date, peak_cases),
        xytext=(peak_date + pd.Timedelta(days=180), peak_cases * 0.88),
        arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.0),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#bdc3c7"),
    )

    ax.set_title("Sri Lanka National Weekly Dengue Cases (2016–2026)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Week Start Date")
    ax.set_ylabel("Reported Dengue Cases")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "01_national_weekly_cases.png")
    plt.close(fig)
    return str(peak_date.date()), peak_cases


def plot_district_burden(clean_df: pd.DataFrame) -> pd.Series:
    totals = clean_df.groupby("district")["cases"].sum().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    colors = ["#c0392b" if v >= totals.quantile(0.8) else "#3478a8" for v in totals.values]
    bars = ax.barh(totals.index, totals.values, color=colors, height=0.72)
    for bar, val in zip(bars, totals.values):
        ax.text(val + totals.max() * 0.01, bar.get_y() + bar.get_height() / 2, f"{int(val):,}", va="center", fontsize=8)

    ax.set_xlim(0, totals.max() * 1.15)
    ax.set_title("Total Reported Dengue Cases by District (2016–2026, All 25 Districts)", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Total Reported Cases")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "02_district_burden_all25.png")
    plt.close(fig)
    return totals.sort_values(ascending=False)


def plot_seasonality(clean_df: pd.DataFrame) -> None:
    monthly = (
        clean_df.groupby("month", as_index=False)
        .agg(mean_cases=("cases", "mean"), mean_rainfall=("rainfall_mm", "mean"))
        .sort_values("month")
    )
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, ax1 = plt.subplots(figsize=(9.8, 4.6))
    ax2 = ax1.twinx()

    ax2.bar(monthly["month"], monthly["mean_rainfall"], color="#5dade2", alpha=0.45, width=0.62, label="Avg weekly rainfall (mm)")
    ax1.plot(monthly["month"], monthly["mean_cases"], color="#c0392b", marker="o", linewidth=2.3, label="Avg weekly cases / district")

    ax1.set_xticks(range(1, 13))
    ax1.set_xticklabels(month_labels)
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Average Weekly Dengue Cases per District", color="#c0392b")
    ax2.set_ylabel("Average Weekly Rainfall (mm)", color="#2874a6")
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    ax1.set_title("Seasonality: Average Weekly Dengue Cases vs. Rainfall (All 25 Districts)", fontsize=12.5, fontweight="bold", pad=12)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "03_seasonality_monsoon.png")
    plt.close(fig)


def plot_weather_lag_correlations(clean_df: pd.DataFrame) -> pd.DataFrame:
    df = clean_df.sort_values(["district", "start_date"]).copy()
    weather_vars = {
        "rainfall_mm": "Rainfall (mm)",
        "rain_days": "Rain days (>=1mm)",
        "temp_mean_c": "Mean temp (C)",
        "humidity_pct": "Humidity (%)",
        "wind_max_kmh": "Max wind (km/h)",
    }

    records = []
    for var, label in weather_vars.items():
        for lag in range(0, 5):
            lagged = df.groupby("district")[var].shift(lag)
            corr = lagged.corr(df["cases"], method="spearman")
            records.append({"variable": label, "lag_weeks": lag, "spearman_r": corr})

    corr_df = pd.DataFrame(records)
    piv = corr_df.pivot(index="lag_weeks", columns="variable", values="spearman_r")

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for col in piv.columns:
        ax.plot(piv.index, piv[col], marker="o", linewidth=2.0, label=col)
    ax.axhline(0, color="#2c3e50", linewidth=0.9, linestyle="--")
    ax.set_xticks(range(0, 5))
    ax.set_xlabel("Weather Lag (Weeks Before Dengue Report)")
    ax.set_ylabel("Spearman Correlation with Weekly Cases")
    ax.set_title("Lagged Weather Correlation with Dengue Cases (2016–2026)", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(loc="best", frameon=True, ncol=2)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "04_weather_lag_correlation.png")
    plt.close(fig)
    return piv


def plot_class_balance(feat_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

    # Left: Train vs Test risk balance
    summary = (
        feat_df.groupby("split")["high_risk_next_week"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
        .reindex(["train", "test"])
        * 100.0
    )
    x = np.arange(2)
    width = 0.34
    low_vals = summary[0].values
    high_vals = summary[1].values
    b1 = axes[0].bar(x - width / 2, low_vals, width, label="Low risk (0)", color="#2e86ab")
    b2 = axes[0].bar(x + width / 2, high_vals, width, label="High risk (1)", color="#c0392b")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"Train\n(n={(feat_df['split']=='train').sum():,})", f"Test\n(n={(feat_df['split']=='test').sum():,})"])
    axes[0].set_ylim(0, 92)
    axes[0].set_ylabel("Percentage of Weeks (%)")
    axes[0].set_title("Class Balance: Train vs Test Split", fontweight="bold")
    axes[0].legend(frameon=True)

    # Right: Histogram of weekly cases (log1p scale shows right-skewness clearly)
    axes[1].hist(np.log1p(feat_df["cases"]), bins=32, color="#3478a8", edgecolor="white", alpha=0.9)
    axes[1].set_xlabel("log(1 + Weekly Cases)")
    axes[1].set_ylabel("Number of District-Weeks")
    axes[1].set_title("Skewed Case Distribution (log1p Scale)", fontweight="bold")

    fig.tight_layout()
    fig.savefig(REPORT_DIR / "05_class_balance_and_split.png")
    plt.close(fig)


def plot_correlation_heatmap(feat_df: pd.DataFrame) -> None:
    cols = [
        "cases",
        "cases_lag_1",
        "cases_lag_2",
        "cases_roll_mean_4",
        "rainfall_mm",
        "rainfall_roll_sum_4",
        "rain_days_roll_sum_4",
        "temp_mean_c",
        "humidity_pct",
        "wind_max_kmh",
        "high_risk_next_week",
    ]
    corr = feat_df[cols].corr()

    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticklabels(cols, fontsize=8.5)

    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr.values[i, j]
            text_color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.2, color=text_color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson Correlation (r)")
    ax.set_title("Feature Correlation Matrix (Note Strong Multicollinearity Among Case Lags)", fontsize=11.5, fontweight="bold", pad=12)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "06_correlation_heatmap.png")
    plt.close(fig)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    clean_df = pd.read_csv(CLEAN_PATH, parse_dates=["start_date", "end_date"])
    feat_df = pd.read_csv(FEATURES_PATH)

    peak_date, peak_cases = plot_national_trend(clean_df)
    district_totals = plot_district_burden(clean_df)
    plot_seasonality(clean_df)
    lag_corr_piv = plot_weather_lag_correlations(clean_df)
    plot_class_balance(feat_df)
    plot_correlation_heatmap(feat_df)

    # Save crisp text summary for report & slides
    total_cases = int(clean_df["cases"].sum())
    top5 = district_totals.head(5)
    bottom5 = district_totals.tail(5)
    top5_share = top5.sum() / total_cases * 100.0
    skewness = float(clean_df["cases"].skew())

    lines = [
        "=== EDA Summary: Sri Lanka Weekly Dengue Cases & Weather (2016-2026) ===",
        f"Cleaned records: {len(clean_df):,} rows x {clean_df.shape[1]} cols ({clean_df['district'].nunique()} districts)",
        f"Date range: {clean_df['start_date'].min().date()} to {clean_df['end_date'].max().date()}",
        f"Total reported dengue cases: {total_cases:,}",
        f"National peak week: {peak_date} ({peak_cases:,} cases)",
        f"Weekly cases skewness (district level): {skewness:.2f} (strongly right-skewed)",
        f"Top 5 districts share of all cases: {top5_share:.1f}%",
        "",
        "Top 5 districts (total cases):",
        *[f"  - {d}: {int(v):,}" for d, v in top5.items()],
        "",
        "Bottom 5 districts (total cases):",
        *[f"  - {d}: {int(v):,}" for d, v in bottom5.items()],
        "",
        "Train / Test split (from features.csv):",
        f"  - Train (< 2025-01-01): {(feat_df['split']=='train').sum():,} rows | High risk: {feat_df.loc[feat_df['split']=='train','high_risk_next_week'].mean():.1%}",
        f"  - Test (>= 2025-01-01): {(feat_df['split']=='test').sum():,} rows | High risk: {feat_df.loc[feat_df['split']=='test','high_risk_next_week'].mean():.1%}",
        "",
        "Spearman correlation between lagged weather and weekly cases:",
        lag_corr_piv.round(3).to_string(),
        "",
        "Charts saved in report/:",
        "  - 01_national_weekly_cases.png",
        "  - 02_district_burden_all25.png",
        "  - 03_seasonality_monsoon.png",
        "  - 04_weather_lag_correlation.png",
        "  - 05_class_balance_and_split.png",
        "  - 06_correlation_heatmap.png",
    ]
    summary_text = "\n".join(lines) + "\n"
    (REPORT_DIR / "eda_summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
