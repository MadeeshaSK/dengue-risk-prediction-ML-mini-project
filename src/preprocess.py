"""Clean raw Sri Lanka dengue+weather data and engineer ML features with zero data leakage.

Inputs:
    data/sri_lanka_dengue_weather.csv  (from src/collect_data.py)

Outputs:
    data/sri_lanka_dengue_clean.csv    (cleaned weekly table, ready to publish on Kaggle)
    data/features.csv                  (ML-ready feature matrix with train/test split & target)
    models/district_thresholds.json    (per-district training-only thresholds for the Streamlit app)

Data-quality rules applied (all detected programmatically, no manual value edits):
1. Duplicate-week removal: drop dates where >= 20 of 25 districts have identical case counts
   to the immediately preceding reporting week (upstream duplicated report).
2. Column-shifted week removal: drop dates where Colombo's cases collapse below 20% of its
   local 7-week median (> 100) WHILE Matale surges > 5x its local 7-week median (known
   upstream PDF column-shift error in 2026 weeks 14, 24, and 37).
3. Strict temporal split: train = start_date < 2025-01-01, test = start_date >= 2025-01-01.
4. Leakage-free target definition: each district's High-risk threshold is its 75th percentile
   of weekly cases computed on the TRAINING SET ONLY (minimum floor of 5 cases).
5. Strict next-week target alignment: only keep rows where the next observation for the same
   district is strictly 1 reporting week away (gap <= 10 days to allow the 2025->2026 Sat->Mon
   calendar switch, excluding larger gaps like Puttalam's missing week or dropped corrupt weeks).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = ROOT_DIR / "data" / "sri_lanka_dengue_weather.csv"
CLEAN_OUTPUT_PATH = ROOT_DIR / "data" / "sri_lanka_dengue_clean.csv"
FEATURES_OUTPUT_PATH = ROOT_DIR / "data" / "features.csv"
THRESHOLDS_OUTPUT_PATH = ROOT_DIR / "models" / "district_thresholds.json"

SPLIT_DATE = pd.Timestamp("2025-01-01")
MIN_THRESHOLD_CASES = 5.0
QUANTILE_THRESHOLD = 0.75
MAX_WEEK_GAP_DAYS = 10  # Allows normal 7d weeks + 9d Sat->Mon switch at end of 2025


def detect_bad_dates(df: pd.DataFrame) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
    """Detect upstream duplicated weeks and column-shifted weeks across all 25 districts."""
    piv = df.pivot(index="start_date", columns="district", values="cases").sort_index()

    # 1. Exact duplicate weeks across >= 20 districts compared to previous week.
    same_as_prev = (piv == piv.shift(1)).sum(axis=1)
    duplicate_dates = piv.index[same_as_prev >= 20].tolist()

    # 2. Column-shifted weeks: Colombo crashes (< 20% of local median) while Matale spikes (> 5x).
    col_med = piv["Colombo"].rolling(7, center=True, min_periods=3).median()
    mat_med = piv["Matale"].rolling(7, center=True, min_periods=3).median()
    shifted_mask = (
        (col_med > 100)
        & (piv["Colombo"] < 0.2 * col_med)
        & (mat_med > 0)
        & (piv["Matale"] > 5.0 * mat_med)
    )
    shifted_dates = piv.index[shifted_mask].tolist()

    return duplicate_dates, shifted_dates


def clean_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw weekly dengue+weather table and return the publishable clean dataset."""
    df = raw_df.copy()
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["end_date"] = pd.to_datetime(df["end_date"])
    df = df.sort_values(["district", "start_date"]).reset_index(drop=True)

    # Drop any unexpected negative cases or missing weather rows (sanity guard).
    df = df[df["cases"] >= 0].dropna(
        subset=["rainfall_mm", "temp_mean_c", "temp_max_c", "temp_min_c", "humidity_pct"]
    )

    dup_dates, shifted_dates = detect_bad_dates(df)
    print(f"Detected duplicate-week dates ({len(dup_dates)}): {[str(d.date()) for d in dup_dates]}")
    print(f"Detected column-shifted dates ({len(shifted_dates)}): {[str(d.date()) for d in shifted_dates]}")

    bad_dates = set(dup_dates) | set(shifted_dates)
    clean_df = df[~df["start_date"].isin(bad_dates)].copy()
    clean_df = clean_df.sort_values(["district", "start_date"]).reset_index(drop=True)

    # Recalculate clean calendar year & month from start_date (fixes mislabeled 2025-12-20 epi_year=2026).
    clean_df["year"] = clean_df["start_date"].dt.year
    clean_df["month"] = clean_df["start_date"].dt.month

    print(
        f"Cleaned rows: {len(clean_df):,} (removed {len(df) - len(clean_df):,} corrupted/duplicate rows) | "
        f"{clean_df['district'].nunique()} districts"
    )
    return clean_df


def build_features(clean_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Engineer biologically motivated lag/rolling features and leakage-free target labels."""
    df = clean_df.sort_values(["district", "start_date"]).copy()

    # Step 1: Compute per-district baseline & risk threshold strictly on TRAINING data (< 2025).
    train_only = df[df["start_date"] < SPLIT_DATE]
    district_stats: dict[str, dict[str, float]] = {}
    for district, grp in train_only.groupby("district"):
        median_val = float(grp["cases"].median())
        mean_val = float(grp["cases"].mean())
        q75_val = float(grp["cases"].quantile(QUANTILE_THRESHOLD))
        threshold = float(max(MIN_THRESHOLD_CASES, np.ceil(q75_val)))
        district_stats[district] = {
            "train_median": round(median_val, 2),
            "train_mean": round(mean_val, 2),
            "train_q75_raw": round(q75_val, 2),
            "high_risk_threshold": threshold,
        }

    df["district_train_median"] = df["district"].map(lambda d: district_stats[d]["train_median"])
    df["district_train_q75"] = df["district"].map(lambda d: district_stats[d]["high_risk_threshold"])

    # Step 2: Engineer lag & rolling features strictly within each district using past/current values only.
    engineered_parts: list[pd.DataFrame] = []
    for district, grp in df.groupby("district", sort=True):
        g = grp.sort_values("start_date").copy()

        # Autoregressive case history
        for lag in (1, 2, 3, 4):
            g[f"cases_lag_{lag}"] = g["cases"].shift(lag)
        g["cases_roll_mean_4"] = g["cases"].rolling(4, min_periods=4).mean()
        g["cases_roll_std_4"] = g["cases"].rolling(4, min_periods=4).std().fillna(0.0)
        g["cases_roll_max_4"] = g["cases"].rolling(4, min_periods=4).max()
        g["cases_trend_1w"] = g["cases"] - g["cases_lag_1"]
        g["cases_trend_2w"] = g["cases"] - g["cases_lag_2"]
        g["cases_ratio_to_median"] = g["cases"] / g["district_train_median"].clip(lower=1.0)
        g["cases_ratio_to_threshold"] = g["cases"] / g["district_train_q75"].clip(lower=1.0)

        # Weather lags (2-4 week mosquito breeding & extrinsic incubation period)
        for lag in (1, 2, 3, 4):
            g[f"rainfall_lag_{lag}"] = g["rainfall_mm"].shift(lag)
        g["rainfall_roll_sum_4"] = g["rainfall_mm"].rolling(4, min_periods=4).sum()
        g["rain_days_lag_2"] = g["rain_days"].shift(2)
        g["rain_days_roll_sum_4"] = g["rain_days"].rolling(4, min_periods=4).sum()

        g["temp_mean_lag_2"] = g["temp_mean_c"].shift(2)
        g["temp_mean_lag_4"] = g["temp_mean_c"].shift(4)
        g["temp_mean_roll_4"] = g["temp_mean_c"].rolling(4, min_periods=4).mean()
        g["temp_range_c"] = g["temp_max_c"] - g["temp_min_c"]

        g["humidity_lag_2"] = g["humidity_pct"].shift(2)
        g["humidity_lag_4"] = g["humidity_pct"].shift(4)
        g["humidity_roll_4"] = g["humidity_pct"].rolling(4, min_periods=4).mean()

        g["wind_roll_4"] = g["wind_max_kmh"].rolling(4, min_periods=4).mean()

        # Cyclical seasonality (captures Sri Lanka's SW and NE monsoons smoothly)
        g["month_sin"] = np.sin(2.0 * np.pi * g["month"] / 12.0)
        g["month_cos"] = np.cos(2.0 * np.pi * g["month"] / 12.0)
        week_num = g["start_date"].dt.isocalendar().week.astype(int).clip(upper=52)
        g["week_sin"] = np.sin(2.0 * np.pi * week_num / 52.0)
        g["week_cos"] = np.cos(2.0 * np.pi * week_num / 52.0)

        # Current-week risk flag (used for naive persistence baseline)
        g["high_risk_current_week"] = (g["cases"] >= g["district_train_q75"]).astype(int)

        # Target: strictly next reporting week's cases and High/Low risk label
        g["next_start_date"] = g["start_date"].shift(-1)
        g["next_gap_days"] = (g["next_start_date"] - g["start_date"]).dt.days
        g["cases_next_week"] = g["cases"].shift(-1)
        g["high_risk_next_week"] = (g["cases_next_week"] >= g["district_train_q75"]).astype(float)

        # Gap across the 4-week lag window (recorded only, NOT used to filter rows:
        # some lag features therefore span a missing or removed week).
        g["prev_gap_4_days"] = (g["start_date"] - g["start_date"].shift(4)).dt.days

        engineered_parts.append(g)

    feat_df = pd.concat(engineered_parts, ignore_index=True)

    # Keep only rows with complete lag history AND strictly contiguous next week target.
    before_rows = len(feat_df)
    feat_df = feat_df.dropna(subset=["cases_lag_4", "rainfall_lag_4", "cases_next_week"])
    feat_df = feat_df[
        (feat_df["next_gap_days"] >= 5) & (feat_df["next_gap_days"] <= MAX_WEEK_GAP_DAYS)
    ].copy()
    feat_df["cases_next_week"] = feat_df["cases_next_week"].astype(int)
    feat_df["high_risk_next_week"] = feat_df["high_risk_next_week"].astype(int)

    # Assign chronological split based on target week (so no train row predicts into test period!).
    feat_df["split"] = np.where(feat_df["next_start_date"] < SPLIT_DATE, "train", "test")

    # Format dates as ISO strings and drop temporary helper columns.
    feat_df["start_date"] = feat_df["start_date"].dt.strftime("%Y-%m-%d")
    feat_df["end_date"] = feat_df["end_date"].dt.strftime("%Y-%m-%d")
    feat_df["next_start_date"] = feat_df["next_start_date"].dt.strftime("%Y-%m-%d")
    feat_df = feat_df.drop(columns=["prev_gap_4_days"])
    feat_df = feat_df.sort_values(["district", "start_date"]).reset_index(drop=True)

    print(
        f"Feature rows: {len(feat_df):,} (dropped {before_rows - len(feat_df):,} boundary/gap rows)"
    )
    return feat_df, district_stats


def main() -> None:
    raw_df = pd.read_csv(INPUT_PATH)
    clean_df = clean_dataset(raw_df)

    # Save publishable cleaned dataset (ISO dates, zero duplicates/shifted weeks).
    clean_out = clean_df.copy()
    clean_out["start_date"] = clean_out["start_date"].dt.strftime("%Y-%m-%d")
    clean_out["end_date"] = clean_out["end_date"].dt.strftime("%Y-%m-%d")
    clean_out.to_csv(CLEAN_OUTPUT_PATH, index=False)

    # Build leakage-free ML feature table + per-district thresholds JSON.
    feat_df, district_stats = build_features(clean_df)
    feat_df.to_csv(FEATURES_OUTPUT_PATH, index=False)

    THRESHOLDS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLDS_OUTPUT_PATH.write_text(json.dumps(district_stats, indent=2), encoding="utf-8")

    # Print crisp verification summary
    train_df = feat_df[feat_df["split"] == "train"]
    test_df = feat_df[feat_df["split"] == "test"]
    print("\n=== Preprocessing Summary ===")
    print(f"Clean CSV saved:     {CLEAN_OUTPUT_PATH} ({len(clean_out):,} rows x {clean_out.shape[1]} cols)")
    print(f"Features CSV saved:  {FEATURES_OUTPUT_PATH} ({len(feat_df):,} rows x {feat_df.shape[1]} cols)")
    print(f"Thresholds saved:    {THRESHOLDS_OUTPUT_PATH} ({len(district_stats)} districts)")
    print(
        f"\nTrain split (< {SPLIT_DATE.date()}): {len(train_df):,} rows | "
        f"High risk: {train_df['high_risk_next_week'].sum():,} ({train_df['high_risk_next_week'].mean():.1%})"
    )
    print(
        f"Test split (>= {SPLIT_DATE.date()}): {len(test_df):,} rows | "
        f"High risk: {test_df['high_risk_next_week'].sum():,} ({test_df['high_risk_next_week'].mean():.1%})"
    )
    print("\nSample district thresholds (training-only 75th percentile, floor=5):")
    for d in ["Colombo", "Gampaha", "Kandy", "Galle", "Jaffna", "Mannar", "Nuwara Eliya"]:
        st = district_stats[d]
        print(f"  {d:14s} median={st['train_median']:6.1f}  q75={st['train_q75_raw']:6.1f}  threshold={int(st['high_risk_threshold'])}")


if __name__ == "__main__":
    main()
