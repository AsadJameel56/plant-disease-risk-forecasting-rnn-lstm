# Narration Script — Plant Disease Risk Forecasting (Part B)

Read this aloud while showing `slides.pdf`. Easy English, about 5 minutes at a calm
pace. Pause briefly between slides.

## Slide 1 — Title (0:00–0:25)
"Assalam-o-Alaikum. My name is Asad Jameel, roll number SU92-BSCSM-F23-722. This is
Part B of my Deep Learning plant disease project: Plant Disease Risk Forecasting with
an RNN and an LSTM. In Part A, I detected disease from a leaf photo. In Part B, I
forecast disease risk from weather, so both parts work as one system."

## Slide 2 — Part A recap (0:25–0:55)
"First, a quick recap of Part A. I used TensorFlow and MobileNetV2 transfer learning
on the PlantVillage dataset, with thirty-eight classes. The model reached ninety-six
point two eight percent test accuracy, and its demo is live on Vercel. Part A answers
the question: what disease is on this leaf? But it works only after symptoms appear
and a photo is taken. That is why Part B is needed."

## Slide 3 — How the parts connect (0:55–1:25)
"Part B is the early-warning half. It looks at the previous fourteen days of weather
and forecasts tomorrow's late-blight risk. If the risk is Moderate or High, the
farmer goes to the field and checks potato and tomato leaves. If there are suspect
spots, he takes a photo, and Part A confirms the disease. So Part B warns, the farmer
scouts, and Part A confirms."

## Slide 4 — The forecasting problem (1:25–1:55)
"Late blight is a serious potato and tomato disease, and it is also one of the
classes in Part A. Research guidance says it spreads in cool, wet conditions:
temperature between ten and twenty-five degrees, and humidity at or above ninety
percent. So my target is tomorrow's number of favourable hours. Below six hours is
Low risk, six to ten is Moderate, and above ten is High."

## Slide 5 — Dataset I collected (1:55–2:30)
"I collected the dataset myself with a script. It queries the Open-Meteo weather
archive for Lahore, every hour, from twenty twenty to November twenty twenty-six.
That is sixty thousand, six hundred and twenty-four hourly rows, with zero missing
values. Then I combined each day into features like minimum and maximum temperature,
humidity, rain, dew point and favourable hours. In total, two thousand five hundred
and twenty-six days."

## Slide 6 — Splits and the main challenge (2:30–3:00)
"I split the data by time, not randomly: seventy percent training, fifteen percent
validation, and fifteen percent test, the same for both models. The scaler was fitted
only on training data, so no future information leaks. The main challenge is that
seventy percent of days have zero favourable hours, and only about three percent are
High risk. So the model must learn rare risky days, not only easy safe days."

## Slide 7 — RNN and LSTM from scratch (3:00–3:35)
"Both models are built from scratch in NumPy. No TensorFlow, no PyTorch. I wrote the
forward pass, backpropagation through time, the Adam optimiser and gradient clipping
myself, and I verified the gradients with a numerical gradient check. The RNN has one
hidden state that is overwritten every day. The LSTM has gates and a cell state, so
it can remember humidity trends for longer."

## Slide 8 — Training (3:35–4:00)
"Training was fair: same data, same hidden size of thirty-two, same seed, same
learning rate, and early stopping on validation error. The RNN's best epoch was ten,
and the LSTM's best epoch was eight. After that, validation error started rising,
which shows overfitting to common Low-risk days. The training curves are in the
repository and the report."

## Slide 9 — Results (4:00–4:40)
"On the held-out test year, three hundred and seventy-seven days, the LSTM won:
mean absolute error one point two seven hours, and risk-category accuracy ninety-four
point four percent. The RNN was close, at one point two nine hours. Honestly, a simple
baseline, tomorrow equals today, had lower error, because most days are zero. But the
LSTM had better RMSE, better R-squared, and only two false alerts, compared with
twelve for the baseline. Still, both models caught less than half of the alert days,
so this is support for scouting, not a perfect alarm."

## Slide 10 — Limitations and conclusion (4:40–5:10)
"Finally, the limitations. Part B forecasts favourable weather, not real disease
cases, because I do not have field disease data. That is why Part A confirmation is
important. In conclusion, Part A detects disease from a photo, and Part B warns
before symptoms using weather sequences. Together they form one complete plant-health
system. Thank you for listening. The code, dataset, weights, report and live demo
links are in the description."
