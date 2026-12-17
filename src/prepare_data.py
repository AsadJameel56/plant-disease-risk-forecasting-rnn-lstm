"""Aggregate hourly weather to daily features and build chronological splits.

Part B task: from the previous 14 days, forecast tomorrow's number of
late-blight-favourable hours in Lahore. An hour is favourable when
10 <= temperature <= 25 degC AND relative humidity >= 90%, following
published late-blight guidance (UF/IFAS; Hutton criteria, AHDB/James Hutton
Institute 2017). This is a forecast of disease-favourable conditions (risk),
not of observed disease cases.

Risk categories from favourable hours: Low < 6 h, Moderate 6-10 h,
High > 10 h (thresholds derived from the Hutton >=6 h RH>=90% criterion and
the UF/IFAS >10 h leaf-wetness guidance).

Design decisions:
- Daily features: tmin, tmax, tmean, RH mean, RH max, hours RH>=90,
  favourable hours, log1p(precipitation), dew-point mean, wind max,
  sin/cos of day-of-year. Precipitation is log-transformed (right-skewed).
- Split chronological by TARGET date, approx. 70/15/15, identical for both
  models. Windows use only days strictly before the target day.
- Scaler statistics fitted on TRAIN period only; sin/cos left unscaled.
- Target standardised with train mean/std; predictions are clipped to
  [0, 24] hours at evaluation/demo time (a day has 24 hours).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 14
FEATURES = ["tmin_c", "tmax_c", "tmean_c", "rh_mean_pct", "rh_max_pct",
            "hours_rh90", "favourable_hours", "precip_log1p",
            "dewpoint_mean_c", "wind_max_kmh", "doy_sin", "doy_cos"]
SCALED_FEATURES = [f for f in FEATURES if f not in ("doy_sin", "doy_cos")]
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15


def risk_category(hours: float) -> str:
    if hours < 6:
        return "Low"
    if hours <= 10:
        return "Moderate"
    return "High"


def load_and_aggregate(raw_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load hourly CSV, clean, and aggregate to one row per day."""
    df = pd.read_csv(raw_path, parse_dates=["timestamp"])
    report = {"raw_hourly_rows": int(len(df))}
    df = df.sort_values("timestamp")
    dup = int(df.duplicated(subset="timestamp").sum())
    df = df.drop_duplicates(subset="timestamp", keep="first")
    report["duplicate_timestamps_removed"] = dup

    full = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h")
    missing_hours = int(len(full) - len(df))
    df = df.set_index("timestamp").reindex(full).rename_axis("timestamp").reset_index()
    report["missing_hours_inserted"] = missing_hours
    cols = ["temperature_c", "relative_humidity_pct", "dew_point_c",
            "precipitation_mm", "wind_speed_kmh"]
    report["missing_values_before_fill"] = {c: int(df[c].isna().sum()) for c in cols}
    for col in ["temperature_c", "relative_humidity_pct", "dew_point_c", "wind_speed_kmh"]:
        df[col] = df[col].interpolate(method="linear", limit_direction="both")
    df["precipitation_mm"] = df["precipitation_mm"].fillna(0.0)
    df["relative_humidity_pct"] = df["relative_humidity_pct"].clip(0, 100)
    report["missing_values_after_fill"] = int(df[cols].isna().sum().sum())

    df["date"] = df["timestamp"].dt.normalize()
    df["is_rh90"] = (df["relative_humidity_pct"] >= 90).astype(int)
    df["is_favourable"] = ((df["temperature_c"] >= 10) & (df["temperature_c"] <= 25)
                           & (df["relative_humidity_pct"] >= 90)).astype(int)
    daily = df.groupby("date").agg(
        hours_in_day=("timestamp", "count"),
        tmin_c=("temperature_c", "min"), tmax_c=("temperature_c", "max"),
        tmean_c=("temperature_c", "mean"),
        rh_mean_pct=("relative_humidity_pct", "mean"),
        rh_max_pct=("relative_humidity_pct", "max"),
        hours_rh90=("is_rh90", "sum"),
        favourable_hours=("is_favourable", "sum"),
        precipitation_mm=("precipitation_mm", "sum"),
        dewpoint_mean_c=("dew_point_c", "mean"),
        wind_max_kmh=("wind_speed_kmh", "max"),
    ).reset_index()
    daily["precip_log1p"] = np.log1p(daily["precipitation_mm"].clip(lower=0))
    doy = daily["date"].dt.dayofyear.to_numpy(dtype=float)
    daily["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    daily["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    daily["risk_category"] = daily["favourable_hours"].map(risk_category)

    fav = daily["favourable_hours"]
    report.update({
        "daily_rows": int(len(daily)),
        "date_min": str(daily["date"].min().date()),
        "date_max": str(daily["date"].max().date()),
        "days_with_24_hours": int((daily["hours_in_day"] == 24).sum()),
        "target_favourable_hours": {
            "mean": float(fav.mean()), "std": float(fav.std(ddof=0)),
            "median": float(fav.median()), "max": int(fav.max()),
            "zero_days": int((fav == 0).sum()),
            "zero_fraction": float((fav == 0).mean()),
            "category_counts": daily["risk_category"].value_counts().to_dict(),
            "category_fractions": {
                k: float(v) for k, v in
                daily["risk_category"].value_counts(normalize=True).items()},
        },
    })
    return daily, report


def split_boundaries(n_targets: int) -> tuple[int, int]:
    train_end = int(round(n_targets * TRAIN_FRAC))
    return train_end, train_end + int(round(n_targets * VAL_FRAC))


def build_sequences(df: pd.DataFrame) -> dict:
    feats = df[FEATURES].to_numpy(dtype=np.float64)
    fav = df["favourable_hours"].to_numpy(dtype=np.float64)
    dates = df["date"].to_numpy()
    targets = np.arange(WINDOW, len(df))
    return {
        "X_raw": np.stack([feats[i - WINDOW:i] for i in targets]),
        "y_hours": fav[targets],
        "target_dates": dates[targets],
        "last_favourable_hours": fav[targets - 1],
        "target_pos": targets,
    }


def prepare(raw_path: Path | None = None) -> dict:
    raw_path = raw_path or ROOT / "data" / "raw" / "lahore_hourly_weather_raw.csv"
    df, clean_report = load_and_aggregate(raw_path)
    seq = build_sequences(df)
    n = len(seq["y_hours"])
    train_end, val_end = split_boundaries(n)
    slices = {"train": slice(0, train_end), "val": slice(train_end, val_end),
              "test": slice(val_end, n)}

    last_train_input_row = int(seq["target_pos"][train_end - 1]) - 1
    train_daily = df.iloc[: last_train_input_row + 1]
    mean, std = np.zeros(len(FEATURES)), np.ones(len(FEATURES))
    for j, name in enumerate(FEATURES):
        if name in SCALED_FEATURES:
            mean[j] = float(train_daily[name].mean())
            std[j] = float(train_daily[name].std(ddof=0))
    y_mean = float(seq["y_hours"][slices["train"]].mean())
    y_std = float(seq["y_hours"][slices["train"]].std(ddof=0))

    X_scaled = (seq["X_raw"] - mean) / std
    y_scaled = (seq["y_hours"] - y_mean) / y_std
    splits = {name: {
        "X": X_scaled[sl], "y": y_scaled[sl], "y_hours": seq["y_hours"][sl],
        "target_dates": seq["target_dates"][sl],
        "last_favourable_hours": seq["last_favourable_hours"][sl],
    } for name, sl in slices.items()}

    def d(ts) -> str:
        return str(pd.Timestamp(ts).date())

    meta = {
        "window_days": WINDOW, "features": FEATURES,
        "scaled_features": SCALED_FEATURES,
        "feature_mean": mean.tolist(), "feature_std": std.tolist(),
        "target": "favourable_hours tomorrow: hours with 10<=temp<=25C and RH>=90%",
        "target_mean": y_mean, "target_std": y_std,
        "prediction_clip_hours": [0, 24],
        "risk_categories": {"Low": "<6 favourable hours",
                            "Moderate": "6-10 favourable hours",
                            "High": ">10 favourable hours"},
        "scaler_fit": "train period only",
        "split_rule": "chronological by target date, approx 70/15/15, identical for both models",
        "cleaning_and_aggregation": clean_report,
        "splits": {name: {
            "n_sequences": int(len(splits[name]["y"])),
            "target_date_min": d(splits[name]["target_dates"][0]),
            "target_date_max": d(splits[name]["target_dates"][-1]),
            "target_mean_hours": float(splits[name]["y_hours"].mean()),
            "high_risk_days": int((splits[name]["y_hours"] > 10).sum()),
        } for name in slices},
        "train_daily_rows_for_scaler": int(len(train_daily)),
        "train_daily_date_max": d(train_daily["date"].iloc[-1]),
    }
    return {"df": df, "splits": splits, "meta": meta}


def main() -> None:
    result = prepare()
    df, meta = result["df"], result["meta"]
    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = df.copy()
    clean["date"] = clean["date"].dt.date
    clean.to_csv(out_dir / "lahore_daily_disease_risk_features.csv", index=False)
    for name, split in result["splits"].items():
        pd.DataFrame({
            "target_date": pd.to_datetime(split["target_dates"]).date,
            "previous_day_favourable_hours": split["last_favourable_hours"],
            "actual_favourable_hours": split["y_hours"],
            "actual_risk_category": [risk_category(v) for v in split["y_hours"]],
        }).to_csv(out_dir / f"{name}_targets.csv", index=False)
    (out_dir / "splits.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
