# Plant Disease Risk Forecasting (Part B) — RNN vs LSTM

**Student:** Asad Jameel

**Roll No:** SU92-BSCSM-F23-722

**Section:** 7B

**Course:** Deep Learning (CAI601310)

**University:** Superior University Lahore

**Instructor:** Dr. Munir Ahmad *(verify name/spelling before submission)*

---

## Abstract

Part A of this project identifies plant disease from a leaf photograph using
TensorFlow/MobileNetV2 transfer learning on PlantVillage (38 classes, 96.28% test
accuracy). Part B keeps the same Plant Disease topic and adds the missing early-warning
half: a basic RNN and an LSTM, both implemented from scratch in NumPy, forecast
tomorrow's late-blight-favourable hours in Lahore from the previous 14 days of weather.
The dataset was self-collected by script from the Open-Meteo archive (60,624 hourly
rows, 2020-01-01 to 2026-11-30, aggregated to 2,526 days). On the held-out test year
(377 days) the LSTM achieved MAE 1.27 h, RMSE 2.01 h, R² 0.418 and 94.4%
risk-category accuracy, slightly ahead of the RNN (1.29 h, 2.16 h, 0.330, 92.8%).
Persistence had lower MAE (1.16 h) because most days have zero favourable hours, but
worse RMSE/R², category accuracy and false alerts. Part B forecasts
disease-favourable conditions (risk), not observed disease; suspected disease is
confirmed with Part A.

## 1. Introduction: one system, two parts

Plant disease management has two different questions. First, *is disease likely
soon?* Second, *which disease is this?* Part A answers the second question from an
image. Part B answers the first from a weather sequence. The combined workflow is:
Part B forecasts Moderate/High late-blight risk → the farmer scouts potato/tomato
leaves → a suspect leaf is photographed → Part A identifies the disease → a treatment
decision is made. Late blight (*Phytophthora infestans*) is one of Part A's 38
PlantVillage classes, so both parts address the same disease problem with two
different deep-learning paradigms: convolutional transfer learning for images, and
recurrent sequence modelling for time series.

An hour is defined as **late-blight-favourable** when temperature is 10–25 °C and
relative humidity (RH) is at least 90%. UF/IFAS guidance states that late blight
favours 10–25 °C with RH ≥ 90% or leaf-wetness periods exceeding 10 hours. The Hutton
criteria (AHDB / James Hutton Institute, 2017) flag risk after two consecutive days
with minimum temperature ≥ 10 °C and at least 6 hours of RH ≥ 90%. Risk categories
are therefore Low (<6 favourable hours), Moderate (6–10 h) and High (>10 h).

## 2. Dataset collection and preparation

### Collection

`src/collect_data.py` queries the Open-Meteo Historical Weather API (ERA5-based
archive, no API key) for Lahore (latitude 31.5497, longitude 74.3436, timezone
Asia/Karachi), hourly variables temperature, relative humidity, dew point,
precipitation and wind speed, from 2020-01-01 to 2026-11-30. The API returned
60,624 hourly rows with zero missing values, zero duplicate timestamps and zero
missing hours. Query parameters and retrieval metadata are saved in
`data/raw/collection_metadata.json`. This is scripted self-collection from a public
archive; values are reanalysis estimates for the grid cell (31.528997, 74.38995), not
personal sensor readings and not disease observations. Weather data is credited to
Open-Meteo.com under CC BY 4.0.

### Preparation and challenges

Hourly rows are aggregated to 2,526 daily rows. Features per day are minimum,
maximum and mean temperature; mean and maximum RH; hours with RH ≥ 90%; favourable
hours; log1p(precipitation); mean dew point; maximum wind; and sine/cosine of
day-of-year (12 features). Cleaning code handles gaps defensively, but this
collection required no filling.

The main dataset challenge is that the target is **zero-inflated and rare-event**:
favourable hours have mean 1.39 h/day, median 0, maximum 24; 70.3% of days are zero;
only 7.3% are Moderate and 2.6% High. A model can therefore obtain good MAE and
category accuracy by almost always predicting Low, while failing as a warning
system. For that reason alert recall (Moderate-or-High days caught) and false alerts
are reported in addition to MAE/RMSE/R² and category accuracy.

Splits are chronological by target date and identical for both models: train 1,758
sequences (2020-01-15 to 2024-11-06), validation 377 (2024-11-07 to 2025-11-18),
test 377 (2025-11-19 to 2026-11-30). Each input window is the 14 days strictly
before the target day. Scaler statistics are fitted on the training period only.

## 3. Architectures

Both models are implemented from scratch in NumPy (`src/models.py`): forward pass,
backpropagation through time, Adam optimiser and global-norm gradient clipping are
hand-written; no deep-learning framework is used in Part B.

The **vanilla RNN** updates one hidden state,
h_t = tanh(x_t·W_xh + h_(t-1)·W_hh + b_h), and predicts from the final state through
a linear layer. Its single state is overwritten every step, which makes longer
humidity trends harder to retain.

The **LSTM** adds input, forget and output gates and a cell state
(c_t = f_t ⊙ c_(t-1) + i_t ⊙ g_t; h_t = o_t ⊙ tanh(c_t)), allowing it to keep or
discard information over the 14-day window. The forget-gate bias is initialised to 1
(remember by default).

Both use 32 hidden units and identical training budget: MSE on the standardised
target, Adam (lr 0.003), batch size 32, clipping at 1.0, seed 42, up to 200 epochs,
early stopping with patience 25 on validation MSE and best-checkpoint restore.
Parameter counts are 1,473 (RNN) and 5,793 (LSTM). Numerical gradient checks on a
tiny configuration gave maximum relative errors of 4.8e-10 (RNN) and 2.7e-07 (LSTM),
verifying the hand-written BPTT. Predictions are clipped to 0–24 hours. Saved weights
are `models/rnn_weights.npz` and `models/lstm_weights.npz`.

Training challenges were the zero-inflated target (MSE training rewards conservative
forecasts), rare High days (51 in training), and early stopping selecting very early
checkpoints (RNN epoch 10, LSTM epoch 8), after which validation error rose —
consistent with limited signal and overfitting to common Low days.

## 4. Results

Test year 2025-11-19 to 2026-11-30 (377 days; 350 Low, 19 Moderate, 8 High actual;
mean 1.24 favourable hours/day):

| Model | MAE (h) | RMSE (h) | R² | Category accuracy | Alert recall | False alerts |
|---|---|---|---|---|---|---|
| LSTM | 1.27 | 2.01 | 0.418 | 94.4% | 44.4% (12/27) | 2 |
| RNN | 1.29 | 2.16 | 0.330 | 92.8% | 40.7% (11/27) | 7 |
| Persistence | 1.16 | 2.30 | 0.237 | 91.8% | 55.6% (15/27) | 12 |

Validation MAE was 1.17 h (RNN), 1.23 h (LSTM) and 1.07 h (persistence), so the
test ranking between RNN and LSTM reversed relative to validation — the difference
between the two sequence models is small and should not be overstated.

Seasonally, Winter is hardest (test MAE about 2.0 h for both models) because foggy
humid days produce most favourable hours; both models beat persistence there. In
Summer/monsoon both over-predict on mostly-zero days and trail persistence. By actual
risk, persistence is best on Low days; both models beat it on Moderate days; on the
8 High days both badly under-predict peaks (MAE about 6.4–6.6 h) and recall only
1/8 as High, although they often still issue a Moderate alert. Example: on
2026-01-01 the actual value was 16 h (High); RNN predicted 7.88 h and LSTM 7.91 h
(Moderate) — a useful warning to scout, but not a High alarm. On 2025-12-21 (actual
15 h) the LSTM predicted 10.06 h (High) while the RNN predicted 9.71 h (Moderate).

Overall, the LSTM is the better sequence model here — lower test MAE/RMSE, higher
R² and category accuracy, more alerts caught and far fewer false alerts than the
RNN — which fits its gated memory retaining multi-day humidity trends. But neither
model beats persistence on MAE, and alert recall below 50% means Part B is decision
support for scouting, not a stand-alone alarm.

## 5. Limitations

The target is favourable weather derived from published criteria, not observed
disease incidence; inoculum, cultivar resistance, crop stage and spray history are
unknown. Archive grid-cell weather may differ from in-field leaf wetness. The target
is zero-inflated with rare High days, limiting High-risk recall. Results are for one
location and one test year. Part A was trained on PlantVillage images, which can
differ from field photographs. This is a course project, not a farm advisory service.

## 6. Conclusion

Part B completes the Part A plant-disease project as an early-warning sequence
model on the same topic: weather sequences forecast late-blight risk, scouting
follows, and Part A confirms disease from a leaf photo. The from-scratch LSTM
outperformed the from-scratch RNN on the held-out test year, while honest comparison
with persistence shows where sequence models help (RMSE, categories, false alerts)
and where they still struggle (MAE on zero-heavy days, High-day peaks). Future work:
field disease-incidence labels, hourly sequences, alert-focused losses, and more
locations/years.

## Project Links

- Part B GitHub: [ADD PART B GITHUB URL — planned: https://github.com/AsadJameel56/plant-disease-risk-forecasting-rnn-lstm]
- Part B Live Demo (Vercel): [ADD PART B VERCEL DEMO URL]
- Presentation Video (YouTube): [ADD YOUTUBE VIDEO URL]
- Part B Report: [ADD REPORT LINK — planned path: https://github.com/AsadJameel56/plant-disease-risk-forecasting-rnn-lstm/blob/main/report/report.pdf]
- Part A GitHub: https://github.com/AsadJameel56/plant-disease-detection-dl
- Part A Live Demo: https://plant-disease-detection-dl.vercel.app

## References

- Open-Meteo Historical Weather API and terms (CC BY 4.0): https://open-meteo.com/
- University of Florida IFAS, Plant Pathology, Potato late blight environmental
  conditions: https://plantpath.ifas.ufl.edu/extension/spore-report/potato/
- AHDB & James Hutton Institute (2017), Hutton Criteria late-blight warning system.
- Part A: Plant Disease Detection Using Deep Learning (TensorFlow/MobileNetV2,
  PlantVillage, 38 classes), repository and demo linked above.
