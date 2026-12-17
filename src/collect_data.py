"""Collect hourly Lahore weather from the Open-Meteo Historical Weather API.

Self-collection step for Part B: this script queried the public Open-Meteo
archive API (ERA5-based reanalysis, no API key) for Lahore coordinates and
saved the hourly response as CSV. These are archive/model values, not
readings from a personal weather station and not observed disease cases.

Source: https://open-meteo.com/en/docs/historical-weather-api
Terms:  https://open-meteo.com/en/terms (data CC BY 4.0, attribution required)

Usage: python src/collect_data.py [--start 2020-01-01 --end 2026-11-30]
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
API_URL = "https://archive-api.open-meteo.com/v1/archive"
LATITUDE, LONGITUDE, TIMEZONE = 31.5497, 74.3436, "Asia/Karachi"
HOURLY_VARIABLES = [
    "temperature_2m",        # air temperature at 2 m (degC)
    "relative_humidity_2m",  # relative humidity at 2 m (%)
    "dew_point_2m",          # dew point at 2 m (degC)
    "precipitation",         # precipitation in the hour (mm)
    "wind_speed_10m",        # wind speed at 10 m (km/h)
]
COLUMN_NAMES = {
    "time": "timestamp",
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "relative_humidity_pct",
    "dew_point_2m": "dew_point_c",
    "precipitation": "precipitation_mm",
    "wind_speed_10m": "wind_speed_kmh",
}


def fetch(start: str, end: str) -> tuple[pd.DataFrame, dict]:
    params = {
        "latitude": LATITUDE, "longitude": LONGITUDE,
        "start_date": start, "end_date": end,
        "hourly": ",".join(HOURLY_VARIABLES), "timezone": TIMEZONE,
    }
    response = requests.get(API_URL, params=params, timeout=180)
    response.raise_for_status()
    payload = response.json()
    if "hourly" not in payload:
        raise RuntimeError(f"Unexpected API response: {str(payload)[:500]}")
    frame = pd.DataFrame(payload["hourly"]).rename(columns=COLUMN_NAMES)
    metadata = {
        "source": "Open-Meteo Historical Weather API (archive, ERA5-based)",
        "api_url": API_URL, "request_url": response.url,
        "query_parameters": params,
        "retrieval_date": date.today().isoformat(),
        "requested_start_date": start, "requested_end_date": end,
        "returned_start": str(frame["timestamp"].min()),
        "returned_end": str(frame["timestamp"].max()),
        "returned_rows": int(len(frame)),
        "api_latitude": payload.get("latitude"),
        "api_longitude": payload.get("longitude"),
        "api_timezone": payload.get("timezone"),
        "hourly_units": payload.get("hourly_units", {}),
        "attribution": "Weather data by Open-Meteo.com (CC BY 4.0)",
        "collection_method": (
            "Scripted collection: this script queried the public Open-Meteo "
            "archive API for hourly Lahore weather and saved the response as "
            "CSV. Daily features and the late-blight-favourable-hours target "
            "are derived in prepare_data.py. No disease incidence was observed."
        ),
    }
    return frame, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--out", default=str(
        ROOT / "data" / "raw" / "lahore_hourly_weather_raw.csv"))
    args = parser.parse_args()

    frame, metadata = fetch(args.start, args.end)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    meta_path = out_path.parent / "collection_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(frame)} hourly rows -> {out_path}")
    print(f"Range returned: {metadata['returned_start']} .. {metadata['returned_end']}")
    print(f"Metadata -> {meta_path}")
    print("Missing values per column:")
    print(frame.isna().sum().to_string())


if __name__ == "__main__":
    main()
