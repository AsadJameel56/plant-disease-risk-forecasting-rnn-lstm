# Plant Disease Risk Forecasting (Part B) — RNN vs LSTM

Part B of a two-part Deep Learning plant-health project. **Part A** identifies plant
disease from a leaf photograph. **Part B** (this repository) is the early-warning half:
from the previous 14 days of Lahore weather, a basic RNN and an LSTM — both implemented
**from scratch in NumPy** — forecast tomorrow's **late-blight-favourable hours**, so a
farmer knows when to scout the field and confirm suspected disease with Part A.

**Student:** Asad Jameel · **Roll No:** SU92-BSCSM-F23-722 · **Section:** 7B ·
**Course:** Deep Learning (CAI601310), Superior University Lahore ·
**Instructor:** Dr. Munir Ahmad *(verify name/spelling before submission)*

> **Headline result:** On the held-out test year (2025-11-19 to 2026-11-30, 377 days),
> the LSTM achieved MAE **1.27 favourable hours** vs **1.29 h** for the RNN, with
> risk-category accuracy 94.4% vs 92.8%. Honest caveat: the simple persistence baseline
> ("tomorrow = today") had the lowest MAE (1.16 h), because most days have zero
> favourable hours; both neural models beat persistence on RMSE, R², category accuracy
> and false alerts. This forecasts disease-favourable conditions (risk), **not**
> observed disease cases.

## 1. Project Overview

### One system, two parts

| | Part A — Detection | Part B — Early warning (this repo) |
|---|---|---|
| Question | "What disease is on this leaf?" | "Will tomorrow's weather favour late blight?" |
| Input | Leaf photograph | Previous 14 days of weather |
| Model | TensorFlow / MobileNetV2 transfer learning | RNN and LSTM from scratch (NumPy) |
| Data | PlantVillage, 38 classes | Self-collected Lahore hourly weather, 2020–2026 |
| Output | Disease class (test accuracy 96.28%) | Tomorrow's favourable hours + Low/Moderate/High risk |
| Demo | https://plant-disease-detection-dl.vercel.app | Live demo link in §8 |

**Workflow:** Part B forecasts Moderate/High risk → farmer scouts potato/tomato leaves →
suspect leaf is photographed → Part A identifies the disease → treatment decision.
Late blight (*Phytophthora infestans*, potato/tomato) is one of Part A's 38 classes, so
the two parts are about the same disease problem, not two unrelated topics.

### The sequence problem

An hour is **late-blight-favourable** when temperature is 10–25 °C **and** relative
humidity is at least 90%. This definition follows published guidance: UF/IFAS states
late blight favours 10–25 °C with RH ≥ 90% or leaf-wetness periods over 10 hours, and
the Hutton criteria (AHDB / James Hutton Institute, 2017) flag risk after two
consecutive days with minimum temperature ≥ 10 °C and at least 6 hours of RH ≥ 90%.
Risk categories are derived from those thresholds: **Low < 6 h, Moderate 6–10 h,
High > 10 h** favourable hours tomorrow.

## 2. Technologies

- **Python 3** with **NumPy** (RNN, LSTM, backpropagation through time, Adam and
  gradient clipping all hand-implemented — no TensorFlow/PyTorch/Keras in Part B),
  **pandas** (data handling), **matplotlib** (plots), **requests** (data collection).
- **Open-Meteo Historical Weather API** for dataset collection (no API key).
- **HTML/CSS/JavaScript** (no libraries, no CDN) for the Vercel demo; JavaScript
  re-implements RNN/LSTM inference using the exported weights and links to Part A.
- **GitHub** (source, dataset, weights), **Vercel** (live demo).

### How to Run / Reproduce

```bash
pip install -r requirements.txt
python src/collect_data.py      # 1. collect hourly dataset -> data/raw/
python src/prepare_data.py      # 2. clean, aggregate daily, chronological splits
python tests/test_gradient_check.py   # verify hand-written BPTT gradients
python src/train.py             # 3. train RNN + LSTM -> models/*.npz, curves
python src/evaluate.py          # 4. test metrics, plots, demo export
python src/predict.py --ending 2026-11-30   # forecast with saved weights
```

To view the demo locally, open `demo/index.html` in a browser (or serve `demo/` with
any static server). Training is deterministic (seed 42) and takes well under a minute
on a normal laptop. Re-running `collect_data.py` queries the live API, so if Open-Meteo
revises archive values in future, numbers could shift slightly — the committed CSVs are
the exact dataset used for the reported results.

## 3. Dataset

The dataset was **collected by script** for this project (not a ready-made Kaggle file,
not manual sensor readings, and not observed disease cases):
`src/collect_data.py` queries the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
(ERA5-based archive, no API key) for Lahore and saves the hourly response as CSV.

- **Query:** latitude 31.5497, longitude 74.3436 (Lahore; API grid point
  31.528997, 74.38995), timezone `Asia/Karachi`, hourly variables `temperature_2m`,
  `relative_humidity_2m`, `dew_point_2m`, `precipitation`, `wind_speed_10m`,
  from 2020-01-01 to 2026-11-30.
- **Returned:** **60,624 hourly rows** (2020-01-01T00:00 to 2026-11-30T23:00),
  **0 missing values**, 0 duplicate timestamps, 0 missing hours. Full query and
  retrieval metadata: `data/raw/collection_metadata.json`.
- **Aggregation (`src/prepare_data.py`):** hourly rows are grouped into **2,526 days**
  (every day has 24 hours). Daily features: minimum/maximum/mean temperature, mean/max
  relative humidity, hours with RH ≥ 90%, favourable hours, log1p(precipitation),
  mean dew point, maximum wind, and sine/cosine of day-of-year. Cleaning code
  defensively handles gaps (linear interpolation for temperature/humidity/dew
  point/wind, 0 for precipitation, RH clipped to 0–100%), although this collection
  needed no filling. Cleaned daily data:
  `data/processed/lahore_daily_disease_risk_features.csv`.
- **Attribution/terms:** Weather data by [Open-Meteo.com](https://open-meteo.com/)
  under CC BY 4.0. Values are reanalysis/archive estimates for the grid cell, not
  readings from a personal weather station in Lahore.

**Target distribution (important challenge):** favourable hours are highly
zero-inflated — mean 1.39 h/day, median 0, maximum 24, and **70.3% of days have zero**
favourable hours. Risk categories over all 2,526 days: Low 2,276 days (90.1%),
Moderate 184 (7.3%), High 66 (2.6%). Any "always predict Low" rule therefore looks
accurate while being useless as a warning system, which is why alert recall and false
alerts are reported alongside category accuracy.

**Chronological split (identical for both models, by target date, approx. 70/15/15):**

| Split | Sequences | Target dates | Mean favourable h | High-risk days |
|---|---|---|---|---|
| Train | 1,758 | 2020-01-15 to 2024-11-06 | 1.44 | 51 |
| Validation | 377 | 2024-11-07 to 2025-11-18 | 1.28 | 6 |
| Test | 377 | 2025-11-19 to 2026-11-30 | 1.24 | 8 |

Each sequence uses the 14 days strictly before its target day, so no future
information is used. Feature/target standardisation statistics are fitted on the
training period only. Exact split membership: `data/processed/train_targets.csv`,
`val_targets.csv`, `test_targets.csv`.

## 4. Models — RNN and LSTM

Both models are implemented **from scratch in NumPy** in `src/models.py` — forward
pass, backpropagation through time (BPTT), Adam optimiser and gradient clipping are
hand-written. Hand-written gradients were verified by numerical gradient check on a
tiny configuration: maximum relative error **4.8e-10 (RNN)** and **2.7e-07 (LSTM)**
(`tests/test_gradient_check.py`).

**Vanilla RNN** (tanh recurrence):

```
h_t = tanh(x_t·W_xh + h_(t-1)·W_hh + b_h)
y   = h_T·W_hy + b_y
```

**LSTM** (input/forget/output gates + cell state; forget-gate bias initialised to 1):

```
i_t = sigmoid(x_t·W_xi + h_(t-1)·W_hi + b_i)
f_t = sigmoid(x_t·W_xf + h_(t-1)·W_hf + b_f)
g_t = tanh   (x_t·W_xg + h_(t-1)·W_hg + b_g)
o_t = sigmoid(x_t·W_xo + h_(t-1)·W_ho + b_o)
c_t = f_t ⊙ c_(t-1) + i_t ⊙ g_t
h_t = o_t ⊙ tanh(c_t)
y   = h_T·W_hy + b_y
```

|  | RNN | LSTM |
|---|---|---|
| Input | 14 days × 12 features | 14 days × 12 features |
| Hidden units | 32 | 32 |
| Trainable parameters | 1,473 | 5,793 |
| Output | standardised favourable hours (linear, clipped to 0–24) | same |
| Weights file | `models/rnn_weights.npz` | `models/lstm_weights.npz` |

**Training (identical budget for both):** MSE loss on the standardised target,
hand-implemented Adam (lr 0.003), batch size 32, global-norm gradient clipping at
1.0, fixed seed 42, maximum 200 epochs with early stopping (patience 25 on validation
MSE) and best-checkpoint restore. Best epochs: RNN 10 (validation MAE 1.17 h),
LSTM 8 (validation MAE 1.23 h). Mini-batch order is shuffled only within the training
set, never across time periods.

## 5. Test Results

Held-out test year: 2025-11-19 to 2026-11-30, 377 days (350 Low, 19 Moderate,
8 High actual risk days; actual mean 1.24 favourable hours/day).

| Model | Test MAE (h) | Test RMSE (h) | Test R² | Risk-category accuracy | Alert recall* | False alerts |
|---|---|---|---|---|---|---|
| **LSTM** | **1.27** | **2.01** | **0.418** | **94.4%** | 44.4% (12/27) | **2** |
| **RNN** | 1.29 | 2.16 | 0.330 | 92.8% | 40.7% (11/27) | 7 |
| Persistence (tomorrow = today) | **1.16** | 2.30 | 0.237 | 91.8% | **55.6% (15/27)** | 12 |

\*Alert = actual Moderate-or-High day (≥6 favourable hours) flagged as Moderate/High.

**Reading this honestly:** the LSTM is the better of the two sequence models on every
test metric, but persistence wins MAE. That is expected with a zero-inflated target:
on the many zero/low days, repeating yesterday is hard to beat on absolute error,
while the neural models' advantage shows in RMSE/R² (large-risk days), category
accuracy, and far fewer false alerts (LSTM 2 vs persistence 12). Persistence catches
more true alerts (15/27) at the cost of many false alarms; neither model is a reliable
stand-alone alarm yet — alert recall under 50% is the main weakness.

![Training curves](results/training_curves.png)

![Actual vs predicted favourable hours](results/test_predictions.png)

**Example predictions** (full set in `results/example_predictions.csv`):

| Target date | Actual h | Actual risk | RNN h | LSTM h | Persistence h |
|---|---|---|---|---|---|
| 2025-11-19 | 2 | Low | 1.79 | 2.23 | 2 |
| 2025-12-13 | 13 | High | 3.85 | 3.19 | 5 |
| 2025-12-20 | 15 | High | 8.29 | 7.74 | 12 |
| 2025-12-21 | 15 | High | 9.71 | 10.06 | 15 |
| 2026-01-01 | 16 | High | 7.88 | 7.91 | 10 |
| 2026-01-12 | 0 | Low | 0.05 | 0.01 | 0 |
| 2026-06-22 | 0 | Low | 0.94 | 0.00 | 0 |
| 2026-10-07 | 4 | Low | 0.71 | 1.43 | 0 |
| 2026-11-30 | 3 | Low | 0.61 | 2.27 | 0 |

**Where each model did well / struggled** (test MAE in hours, computed):

By season: Winter is hardest (actual mean 2.78 h; RNN 2.01, LSTM 1.99, persistence
2.13) because foggy, humid winter days create most favourable hours. In
Summer/monsoon both models over-predict on mostly-zero days (RNN 0.83, LSTM 0.80 vs
persistence 0.61). In Autumn the LSTM was weakest relative to the RNN (1.67 vs 1.34).

By actual risk: on Low days persistence is best (0.92 vs LSTM 1.02, RNN 1.05). On
Moderate days both models beat persistence (RNN 3.49, LSTM 3.64, persistence 4.26).
On the 8 High days both models badly under-predict the peak (MAE ≈ 6.4–6.6 h vs
persistence 4.63 h) — sudden fog/humidity episodes are only partly predictable from
the previous 14 days, and High days are rare in training (51 of 1,758). High-risk
recall is only 1/8 for both models, although they usually still raise a Moderate
alert on those days. The LSTM's edge is steadier everyday forecasting and fewer false
alerts, consistent with its gated cell state retaining humidity trends better than
the vanilla RNN's single overwritten hidden state.

## 6. Project Files

```
.
├── README.md                  # this file (Part A format)
├── SUBMISSION_CHECKLIST.md    # assignment requirements -> artifacts, link slots
├── linkedin_post_draft.md     # draft LinkedIn post (instructor tag to fill)
├── requirements.txt
├── src/
│   ├── collect_data.py        # self-collect hourly weather from Open-Meteo
│   ├── prepare_data.py        # clean, aggregate daily, chronological splits
│   ├── models.py              # RNN + LSTM from scratch (BPTT, Adam, clipping)
│   ├── train.py               # train both models, save weights + curves
│   ├── evaluate.py            # test metrics, plots, demo weight export
│   └── predict.py             # forecast with saved weights
├── data/
│   ├── raw/                   # hourly CSV + collection_metadata.json
│   └── processed/             # daily features, split target lists, splits.json
├── models/
│   ├── rnn_weights.npz        # saved RNN weights
│   ├── lstm_weights.npz       # saved LSTM weights
│   ├── weights.json           # weights + scaler export for the demo
│   └── metadata.json          # hyperparameters, splits, training info
├── results/                   # metrics.json, example predictions, plots,
│                              # training history, LinkedIn project image
├── demo/                      # Vercel-ready static site (live JS inference,
│                              # links to the Part A demo)
├── report/                    # report.pdf + editable report.md
├── presentation/              # slides.pdf + narration_script.md
└── tests/test_gradient_check.py
```

## 7. Limitations

- **Risk, not disease:** the target is weather favourable to late blight, derived from
  published criteria. No field disease-incidence data was available, and inoculum
  pressure, cultivar resistance, crop stage and spray history are not modelled.
  A High forecast means "scout and confirm with Part A", not "disease is present".
- **Zero-inflated, rare-event target:** 70.3% of days have zero favourable hours and
  only 2.6% are High risk, so MAE favours conservative forecasts and High-day recall
  is poor (1/8 for both models). More years, class-weighted/alert-focused losses, or
  hourly sequence models could help.
- **One location, archive weather:** Lahore grid-cell reanalysis values may differ
  from in-field leaf wetness; results may not transfer to other regions/seasons.
- **Part A link:** Part A was trained on PlantVillage images; field photos can differ
  from dataset images, so Part A confirmation is decision support, not a guaranteed
  agricultural diagnosis.
- Small models trained from scratch for a course project; not a deployed farm advisory
  service and not a substitute for local agricultural extension advice.

## 8. Project Links

- **Part B GitHub Repository:** [ADD PART B GITHUB URL — planned: https://github.com/AsadJameel56/plant-disease-risk-forecasting-rnn-lstm]
- **Part B Live Demo (Vercel):** [ADD PART B VERCEL DEMO URL]
- **Presentation Video (YouTube):** [ADD YOUTUBE VIDEO URL]
- **Part B Project Report:** [ADD REPORT LINK — planned path: https://github.com/AsadJameel56/plant-disease-risk-forecasting-rnn-lstm/blob/main/report/report.pdf]
- **Part A GitHub Repository:** https://github.com/AsadJameel56/plant-disease-detection-dl
- **Part A Live Demo (Vercel):** https://plant-disease-detection-dl.vercel.app

## References / Attribution

- Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), collected
  with `src/collect_data.py`.
- University of Florida IFAS, Plant Pathology — Potato / late blight environmental
  conditions (10–25 °C, RH ≥ 90%, leaf wetness > 10 h):
  https://plantpath.ifas.ufl.edu/extension/spore-report/potato/
- AHDB & James Hutton Institute (2017), Hutton Criteria for potato late blight
  warning (two consecutive days Tmin ≥ 10 °C and ≥ 6 h RH ≥ 90%).
- Part A: Plant Disease Detection Using Deep Learning (TensorFlow/MobileNetV2,
  PlantVillage, 38 classes) — repository and demo linked in §8.
