# LinkedIn Post Draft

**Attach image:** `results/linkedin_project_image.png` (1200×627)
**Before posting:** replace `[INSTRUCTOR TAG]` with the instructor's tagged LinkedIn profile.
Confirm the instructor's correct profile first. Keep the post visibility Public.

---

🌿 Plant Disease Detection (Part A) + Risk Forecasting (Part B) — one system, two deep-learning models

In Part A of my Deep Learning course project at Superior University Lahore, I built a
leaf-photo disease detector with TensorFlow/MobileNetV2 on PlantVillage (38 classes,
96.28% test accuracy).

For Part B, I stayed on the same topic and built the early-warning half: an RNN and an
LSTM, both implemented completely from scratch in NumPy — no TensorFlow, no PyTorch,
even backpropagation through time and Adam are hand-written and gradient-checked.

📊 The task: from the previous 14 days of Lahore weather, forecast tomorrow's
late-blight-favourable hours (10–25 °C with humidity ≥ 90%, following UF/IFAS and
Hutton criteria). I collected the dataset myself with a script querying the
Open-Meteo archive — 60,624 hourly rows (2020–2026) — with strict chronological
train/validation/test splits.

🏆 Held-out test year (377 days):
• LSTM: MAE 1.27 h, risk-category accuracy 94.4%
• RNN: MAE 1.29 h, risk-category accuracy 92.8%
• Persistence baseline: MAE 1.16 h (most days have zero favourable hours — but 12
  false alerts vs the LSTM's 2)

Honest finding: Part B forecasts disease-favourable conditions, not disease itself.
So the workflow is: Part B warns → farmer scouts → Part A confirms from a leaf photo.

🔗 Part B code, dataset and trained weights: https://github.com/AsadJameel56/plant-disease-risk-forecasting-rnn-lstm
🎬 Presentation video: https://youtu.be/bjUHi9Z-kkk
▶️ Part B live demo: https://plant-disease-risk-forecasting-rnn.vercel.app
🌿 Part A demo: https://plant-disease-detection-dl.vercel.app
📦 Part A code: https://github.com/AsadJameel56/plant-disease-detection-dl

Thank you to my instructor [INSTRUCTOR TAG] for the guidance.

#DeepLearning #MachineLearning #LSTM #RNN #PlantDisease #TimeSeries #Python #NumPy #SuperiorUniversity
