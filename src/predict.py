"""Forecast tomorrow's late-blight-favourable hours with saved RNN/LSTM weights.

Examples:
    python src/predict.py --ending 2026-11-30
    python src/predict.py --csv my_last_14_days.csv

CSV needs exactly 14 rows (oldest first) with columns:
date,tmin_c,tmax_c,tmean_c,rh_mean_pct,rh_max_pct,hours_rh90,
favourable_hours,precipitation_mm,dewpoint_mean_c,wind_max_kmh
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_models, predict_hours  # noqa: E402
from prepare_data import WINDOW, risk_category  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW_COLUMNS = ["tmin_c", "tmax_c", "tmean_c", "rh_mean_pct", "rh_max_pct",
               "hours_rh90", "favourable_hours", "precipitation_mm",
               "dewpoint_mean_c", "wind_max_kmh"]


def build_input(frame: pd.DataFrame, metadata: dict) -> dict:
    if len(frame) != WINDOW:
        raise SystemExit(f"Need exactly {WINDOW} days, got {len(frame)}.")
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date")
    doy = frame["date"].dt.dayofyear.to_numpy(dtype=float)
    raw = np.column_stack(
        [frame[c].to_numpy(dtype=float) if c != "precipitation_mm"
         else np.log1p(frame[c].clip(lower=0).to_numpy(dtype=float))
         for c in RAW_COLUMNS]
        + [np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)])
    scaled = (raw - np.array(metadata["feature_mean"])) / np.array(metadata["feature_std"])
    return {"X": scaled.reshape(1, WINDOW, -1),
            "last_favourable_hours": float(frame["favourable_hours"].iloc[-1]),
            "last_date": frame["date"].iloc[-1]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ending", help="Last input date (YYYY-MM-DD) in cleaned dataset")
    parser.add_argument("--csv", help="CSV with 14 daily rows (see docstring)")
    args = parser.parse_args()

    metadata = json.loads((ROOT / "models" / "metadata.json").read_text())
    if args.csv:
        frame = pd.read_csv(args.csv)
    else:
        ending = args.ending or "2026-11-30"
        clean = pd.read_csv(
            ROOT / "data" / "processed" / "lahore_daily_disease_risk_features.csv",
            parse_dates=["date"])
        frame = clean[clean["date"] <= pd.Timestamp(ending)].tail(WINDOW)
        if len(frame) < WINDOW:
            raise SystemExit(f"Not enough data on or before {ending}.")

    split = build_input(frame, metadata)
    models = load_models(metadata)
    print(f"Input: {WINDOW} days ending {split['last_date'].date()} "
          f"(last day favourable hours {split['last_favourable_hours']:.0f})")
    print(f"Forecasting late-blight-favourable hours for "
          f"{(split['last_date'] + pd.Timedelta(days=1)).date()}:")
    for name, model in models.items():
        pred = float(predict_hours(model, split, metadata)[0])
        print(f"  {name.upper():4s} {pred:.2f} h  -> {risk_category(pred)} risk")
    last = split["last_favourable_hours"]
    print(f"  Persistence (same as last day): {last:.2f} h -> {risk_category(last)} risk")
    print("Note: this forecasts disease-favourable conditions (risk), not observed "
          "disease. Confirm suspected disease with the Part A leaf-photo model.")


if __name__ == "__main__":
    main()
