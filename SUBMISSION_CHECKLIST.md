# Submission Checklist — Plant Disease Risk Forecasting (Part B)

Student: Asad Jameel · Roll No SU92-BSCSM-F23-722 · Section 7B ·
Deep Learning (CAI601310), Superior University Lahore.
Instructor: Dr. Munir Ahmad *(verify name/spelling and LinkedIn profile before posting)*.

| # | Requirement | Artifact / status | State |
|---|---|---|---|
| 1 | Sequence problem | Time-series forecasting: tomorrow's late-blight-favourable hours from previous 14 days | ✅ Done |
| 2 | Same topic as Part A, connected | Part B early warning → scouting → Part A leaf-photo diagnosis; workflow in README/report/slides/demo | ✅ Done |
| 3 | Self-collected dataset, gathering documented | `src/collect_data.py` queries Open-Meteo hourly archive; 60,624 rows, metadata in `data/raw/collection_metadata.json` | ✅ Done |
| 4 | Preparation documented | `src/prepare_data.py`: cleaning, daily aggregation, favourable-hours definition, risk categories | ✅ Done |
| 5 | Same train/val/test splits, chronological | 70/15/15 by target date, identical for RNN/LSTM, scaler train-only | ✅ Done |
| 6 | Basic RNN from scratch + weights saved | NumPy RNN, manual BPTT/Adam; `models/rnn_weights.npz` | ✅ Done |
| 7 | LSTM from scratch + weights saved | NumPy LSTM, manual BPTT/Adam; `models/lstm_weights.npz` | ✅ Done |
| 8 | Same held-out test set, suited metric | MAE (hours) primary + RMSE, R², risk-category accuracy, alert recall/false alerts | ✅ Done |
| 9 | Training curves | `results/training_curves.png` + `results/training_history.json` | ✅ Done |
| 10 | Example predictions | `results/example_predictions.csv` (12 days incl. High-risk), demo presets incl. High days | ✅ Done |
| 11 | Where each model did well/struggled | README §5 + report §4 (season/risk breakdowns, alert analysis, honest persistence comparison) | ✅ Done |
| 12 | Follow Part A project format | README order: 1 Overview, 2 Technologies, 3 Dataset, 4 Models, 5 Test Results, 6 Project Files, 7 Limitations, 8 Project Links | ✅ Done |
| 13 | Public GitHub repo: source + dataset + weights + README reproduction | Public repo https://github.com/AsadJameel56/plant-disease-risk-forecasting-rnn-lstm — all 38 files pushed and verified | ✅ Done |
| 14 | Working Vercel demo showing example predictions | `demo/` runs both models live in JS, links to Part A demo. Live at https://plant-disease-risk-forecasting-rnn.vercel.app | ✅ Done |
| 15 | Connect Part A repo back to Part B | Add Part B repo + demo links into Part A repo README, and fix Part A README placeholder Project Links with real URLs | ⏳ To update |
| 16 | Short report | `report/report.pdf` + editable `report/report.md` | ✅ Done |
| 17 | Narrated presentation on YouTube (public/unlisted) | Public on new channel Asad Jameel (@AsadJameel56): https://youtu.be/bjUHi9Z-kkk (AI narration, disclosed in video + description; custom thumbnail pending optional phone verification) | ✅ Done |
| 18 | LinkedIn post: image + description + project link + instructor tag | `linkedin_post_draft.md` + `results/linkedin_project_image.png`. Fill URLs, tag instructor, post Public | ⏳ To post |
| 19 | Submit GitHub + Vercel + report + video + LinkedIn links together in LMS | Slots below | ⏳ To submit |
| 20 | Verify instructor can open each link | Open every link logged-out/incognito before LMS submission | ⏳ To verify |

## Links

- [x] Part B GitHub repository (AsadJameel56, Public): https://github.com/AsadJameel56/plant-disease-risk-forecasting-rnn-lstm
- [x] Part B Vercel live demo URL: https://plant-disease-risk-forecasting-rnn.vercel.app
- [x] Part B report link: https://github.com/AsadJameel56/plant-disease-risk-forecasting-rnn-lstm/blob/main/report/report.pdf
- [x] YouTube presentation URL (Public): https://youtu.be/bjUHi9Z-kkk
- [ ] LinkedIn post URL: ______________________
- [ ] Instructor tagged on LinkedIn (confirm correct profile): ______________________
- [x] Part A GitHub repository: https://github.com/AsadJameel56/plant-disease-detection-dl
- [x] Part A live demo: https://plant-disease-detection-dl.vercel.app
- [ ] Part A README updated with Part B links + its placeholder links fixed
- [x] README §8 + report Project Links updated with real Part B URLs including YouTube
- [x] LinkedIn draft URL placeholders replaced (instructor tag still to fill before posting)
- [ ] All links opened successfully in a private/incognito window (logged-out check)
- [ ] All links submitted together in LMS: date/time ______________________

## Suggested publishing order

1. Create the Public repo `plant-disease-risk-forecasting-rnn-lstm` under AsadJameel56
   and push this folder's contents.
2. Deploy `demo/` on Vercel (root directory = `demo`); verify predictions + Part A
   button on the live URL.
3. Update README §8, report links and LinkedIn draft with real GitHub/Vercel URLs;
   push again. Add Part B links into the Part A repo README and fix its placeholders.
4. Record the presentation from `presentation/slides.pdf` + `narration_script.md`;
   upload to YouTube (public or unlisted); add the URL to README/report and push.
5. Post on LinkedIn using `linkedin_post_draft.md` + project image; tag instructor.
6. Incognito-check every link (Part A + Part B), then submit all links together in LMS.
