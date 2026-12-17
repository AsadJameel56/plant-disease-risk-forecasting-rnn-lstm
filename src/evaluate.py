"""Evaluate saved RNN/LSTM weights on the held-out test set.

Produces results/metrics.json, results/example_predictions.csv,
results/test_predictions.png, models/weights.json and demo/model_data.js
(weights + preset real test examples for the live web demo).

Predictions are clipped to [0, 24] favourable hours. Risk categories:
Low <6 h, Moderate 6-10 h, High >10 h.

Usage: python src/evaluate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import LSTM, VanillaRNN, load_weights  # noqa: E402
from prepare_data import FEATURES, WINDOW, prepare, risk_category  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ["Low", "Moderate", "High"]


def load_models(metadata: dict) -> dict:
    models = {}
    for cls in (VanillaRNN, LSTM):
        model = cls(input_dim=len(FEATURES), hidden_dim=metadata["hidden_dim"],
                    rng=np.random.default_rng(0))
        load_weights(model, ROOT / "models" / f"{model.name}_weights.npz")
        models[model.name] = model
    return models


def predict_hours(model, split: dict, metadata: dict) -> np.ndarray:
    raw = model.predict(split["X"]) * metadata["target_std"] + metadata["target_mean"]
    return np.clip(raw, 0, 24)


def category_accuracy(actual: np.ndarray, pred: np.ndarray) -> dict:
    actual_cat = np.array([risk_category(v) for v in actual])
    pred_cat = np.array([risk_category(v) for v in pred])
    out = {"accuracy": float(np.mean(actual_cat == pred_cat)),
           "actual_counts": {c: int((actual_cat == c).sum()) for c in CATEGORIES},
           "predicted_counts": {c: int((pred_cat == c).sum()) for c in CATEGORIES},
           "recall_by_category": {}}
    for c in CATEGORIES:
        mask = actual_cat == c
        out["recall_by_category"][c] = (
            float(np.mean(pred_cat[mask] == c)) if mask.sum() else None)
    # Alert view: did the model flag Moderate-or-High when it truly was?
    actual_alert, pred_alert = actual >= 6, pred >= 6
    out["alert_moderate_or_high"] = {
        "actual_alert_days": int(actual_alert.sum()),
        "predicted_alert_days": int(pred_alert.sum()),
        "true_alerts_caught": int((actual_alert & pred_alert).sum()),
        "alert_recall": float(np.mean(pred_alert[actual_alert])) if actual_alert.sum() else None,
        "false_alerts": int((~actual_alert & pred_alert).sum()),
    }
    return out


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "mae_hours": float(np.mean(np.abs(err))),
        "rmse_hours": float(np.sqrt(np.mean(err ** 2))),
        "r2": 1.0 - float(np.sum(err ** 2)) / ss_tot,
        "bias_hours": float(np.mean(err)),
        "risk_category": category_accuracy(actual, pred),
    }


def season_of(month: int) -> str:
    return {12: "Winter (Dec-Feb)", 1: "Winter (Dec-Feb)", 2: "Winter (Dec-Feb)",
            3: "Spring (Mar-May)", 4: "Spring (Mar-May)", 5: "Spring (Mar-May)",
            6: "Summer/monsoon (Jun-Sep)", 7: "Summer/monsoon (Jun-Sep)",
            8: "Summer/monsoon (Jun-Sep)", 9: "Summer/monsoon (Jun-Sep)",
            10: "Autumn (Oct-Nov)", 11: "Autumn (Oct-Nov)"}[month]


def main() -> None:
    metadata = json.loads((ROOT / "models" / "metadata.json").read_text())
    prepared = prepare()
    splits, df = prepared["splits"], prepared["df"]
    models = load_models(metadata)

    preds = {name: {split: predict_hours(model, splits[split], metadata)
                    for split in ("train", "val", "test")}
             for name, model in models.items()}
    persistence = {split: splits[split]["last_favourable_hours"] for split in splits}

    result = {"test": {}, "val": {}, "train": {}}
    for split in ("train", "val", "test"):
        actual = splits[split]["y_hours"]
        for name in ("rnn", "lstm"):
            result[split][name] = metrics(actual, preds[name][split])
        result[split]["persistence"] = metrics(actual, persistence[split])

    test = splits["test"]
    dates = pd.to_datetime(test["target_dates"])
    actual = test["y_hours"]
    breakdown = {"by_season": {}, "by_actual_risk": {}}
    seasons = np.array([season_of(m) for m in dates.month])
    for season in ["Winter (Dec-Feb)", "Spring (Mar-May)",
                   "Summer/monsoon (Jun-Sep)", "Autumn (Oct-Nov)"]:
        mask = seasons == season
        if mask.sum():
            breakdown["by_season"][season] = {
                "n_days": int(mask.sum()),
                "actual_mean_hours": float(actual[mask].mean()),
                **{name: float(np.mean(np.abs(preds[name]["test"][mask] - actual[mask])))
                   for name in ("rnn", "lstm")},
                "persistence": float(np.mean(np.abs(persistence["test"][mask] - actual[mask]))),
            }
    for label, mask in [("Low actual (<6 h)", actual < 6),
                        ("Moderate actual (6-10 h)", (actual >= 6) & (actual <= 10)),
                        ("High actual (>10 h)", actual > 10),
                        ("Zero favourable hours", actual == 0)]:
        if mask.sum():
            breakdown["by_actual_risk"][label] = {
                "n_days": int(mask.sum()),
                "actual_mean_hours": float(actual[mask].mean()),
                **{name: float(np.mean(np.abs(preds[name]["test"][mask] - actual[mask])))
                   for name in ("rnn", "lstm")},
                "persistence": float(np.mean(np.abs(persistence["test"][mask] - actual[mask]))),
            }
    result["test_breakdown_mae_hours"] = breakdown
    result["test_period"] = {
        "target_date_min": str(dates.min().date()),
        "target_date_max": str(dates.max().date()),
        "n_days": int(len(actual)),
        "actual_mean_hours": float(actual.mean()),
        "actual_category_counts": {c: int(sum(risk_category(v) == c for v in actual))
                                   for c in CATEGORIES},
    }
    (ROOT / "results" / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")

    # Example predictions: 8 evenly spaced + 4 highest-risk test days.
    idx = set(np.linspace(0, len(actual) - 1, 8).round().astype(int).tolist())
    idx.update(np.argsort(actual)[-4:].tolist())
    idx = np.array(sorted(idx))
    examples = pd.DataFrame({
        "target_date": dates[idx].date,
        "previous_day_favourable_hours": test["last_favourable_hours"][idx],
        "actual_favourable_hours": actual[idx],
        "actual_risk_category": [risk_category(v) for v in actual[idx]],
        "rnn_pred_hours": preds["rnn"]["test"][idx].round(2),
        "rnn_risk_category": [risk_category(v) for v in preds["rnn"]["test"][idx]],
        "lstm_pred_hours": preds["lstm"]["test"][idx].round(2),
        "lstm_risk_category": [risk_category(v) for v in preds["lstm"]["test"][idx]],
        "persistence_pred_hours": persistence["test"][idx],
        "rnn_abs_error_hours": np.abs(preds["rnn"]["test"][idx] - actual[idx]).round(2),
        "lstm_abs_error_hours": np.abs(preds["lstm"]["test"][idx] - actual[idx]).round(2),
    })
    examples.to_csv(ROOT / "results" / "example_predictions.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    axes[0].plot(dates, actual, color="black", lw=1.2, label="Actual favourable hours")
    axes[0].plot(dates, preds["rnn"]["test"], color="#d62728", lw=0.9, alpha=0.8,
                 label=f"RNN (MAE {result['test']['rnn']['mae_hours']:.2f} h)")
    axes[0].plot(dates, preds["lstm"]["test"], color="#1f77b4", lw=0.9, alpha=0.8,
                 label=f"LSTM (MAE {result['test']['lstm']['mae_hours']:.2f} h)")
    axes[0].axhline(6, color="orange", ls="--", lw=1, label="Moderate risk threshold (6 h)")
    axes[0].axhline(10, color="red", ls="--", lw=1, label="High risk threshold (10 h)")
    axes[0].set_ylabel("Late-blight-favourable hours")
    axes[0].set_title("Part B: actual vs RNN vs LSTM favourable hours (held-out test year)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].plot(dates, np.abs(preds["rnn"]["test"] - actual), color="#d62728", lw=0.8, label="RNN |error|")
    axes[1].plot(dates, np.abs(preds["lstm"]["test"] - actual), color="#1f77b4", lw=0.8, label="LSTM |error|")
    axes[1].set_ylabel("|error| (hours)")
    axes[1].set_xlabel("Target date")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "test_predictions.png", dpi=200)
    plt.close(fig)

    export = {
        "window_days": WINDOW, "features": FEATURES,
        "feature_mean": metadata["feature_mean"], "feature_std": metadata["feature_std"],
        "target_mean": metadata["target_mean"], "target_std": metadata["target_std"],
        "hidden_dim": metadata["hidden_dim"], "metrics_test": result["test"],
        "test_period": result["test_period"],
        "weights": {name: {k: v.tolist() for k, v in model.params.items()}
                    for name, model in models.items()},
    }
    (ROOT / "models" / "weights.json").write_text(json.dumps(export) + "\n")

    preset_idx = list(np.linspace(0, len(actual) - 1, 6).round().astype(int))
    for extra in [int(np.argmax(actual)),
                  int(np.argsort(actual)[-2])]:
        if extra not in preset_idx:
            preset_idx.append(extra)
    df_dates = df["date"].to_numpy()
    presets = []
    for i in preset_idx:
        target_date = dates[i]
        pos = int(np.where(df_dates == np.datetime64(target_date))[0][0])
        window = df.iloc[pos - WINDOW:pos]
        presets.append({
            "target_date": str(target_date.date()),
            "actual_favourable_hours": float(actual[i]),
            "actual_risk_category": risk_category(float(actual[i])),
            "python_rnn_pred_hours": float(preds["rnn"]["test"][i]),
            "python_lstm_pred_hours": float(preds["lstm"]["test"][i]),
            "days": [{
                "date": str(pd.Timestamp(r.date).date()),
                "doy": int(pd.Timestamp(r.date).dayofyear),
                "tmin_c": float(r.tmin_c), "tmax_c": float(r.tmax_c),
                "tmean_c": float(r.tmean_c), "rh_mean_pct": float(r.rh_mean_pct),
                "rh_max_pct": float(r.rh_max_pct), "hours_rh90": float(r.hours_rh90),
                "favourable_hours": float(r.favourable_hours),
                "precipitation_mm": float(r.precipitation_mm),
                "dewpoint_mean_c": float(r.dewpoint_mean_c),
                "wind_max_kmh": float(r.wind_max_kmh),
            } for r in window.itertuples()],
        })
    demo_data = dict(export)
    demo_data["presets"] = presets
    (ROOT / "demo" / "model_data.js").write_text(
        "window.MODEL_DATA = " + json.dumps(demo_data) + ";\n")

    for split in ("val", "test"):
        print(split.upper())
        for name in ("rnn", "lstm", "persistence"):
            m = result[split][name]
            print(f"  {name:11s} MAE={m['mae_hours']:.3f} h  RMSE={m['rmse_hours']:.3f} h  "
                  f"R2={m['r2']:.4f}  category acc={m['risk_category']['accuracy']:.3f}")
    print("Wrote metrics.json, example_predictions.csv, test_predictions.png,")
    print("models/weights.json and demo/model_data.js")


if __name__ == "__main__":
    main()
