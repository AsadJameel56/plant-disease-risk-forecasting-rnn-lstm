"use strict";
/* Live RNN + LSTM inference in plain JavaScript.
   Weights/scaler/presets come from model_data.js (exported by src/evaluate.py
   from the same .npz weights used in Python). No external libraries. */

const D = window.MODEL_DATA;

function sigmoid(z) { return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z)))); }

function matVec(matrix, vec) {
  const cols = matrix[0].length, out = new Array(cols).fill(0);
  for (let i = 0; i < vec.length; i++)
    for (let j = 0; j < cols; j++) out[j] += vec[i] * matrix[i][j];
  return out;
}
function add(a, b) { return a.map((v, i) => v + b[i]); }

/* Convert 14 raw days into scaled feature rows, exactly as prepare_data.py. */
function featurise(days) {
  return days.map(d => {
    const raw = [
      d.tmin_c, d.tmax_c, d.tmean_c, d.rh_mean_pct, d.rh_max_pct,
      d.hours_rh90, d.favourable_hours,
      Math.log1p(Math.max(0, d.precipitation_mm)),
      d.dewpoint_mean_c, d.wind_max_kmh,
      Math.sin(2 * Math.PI * d.doy / 365.25),
      Math.cos(2 * Math.PI * d.doy / 365.25),
    ];
    return raw.map((v, j) => (v - D.feature_mean[j]) / D.feature_std[j]);
  });
}

function rnnForward(X, w) {
  let h = new Array(D.hidden_dim).fill(0);
  for (const x of X) {
    const z = add(add(matVec(w.Wxh, x), matVec(w.Whh, h)), w.bh);
    h = z.map(v => Math.tanh(v));
  }
  return matVec(w.Why, h)[0] + w.by[0];
}

function lstmForward(X, w) {
  const H = D.hidden_dim;
  let h = new Array(H).fill(0), c = new Array(H).fill(0);
  for (const x of X) {
    const z = add(add(matVec(w.Wx, x), matVec(w.Wh, h)), w.b);
    const i = z.slice(0, H).map(sigmoid);
    const f = z.slice(H, 2 * H).map(sigmoid);
    const g = z.slice(2 * H, 3 * H).map(v => Math.tanh(v));
    const o = z.slice(3 * H, 4 * H).map(sigmoid);
    c = c.map((cv, k) => f[k] * cv + i[k] * g[k]);
    h = o.map((ov, k) => ov * Math.tanh(c[k]));
  }
  return matVec(w.Why, h)[0] + w.by[0];
}

function riskCategory(hours) {
  if (hours < 6) return "Low";
  if (hours <= 10) return "Moderate";
  return "High";
}

function predictBoth(days) {
  const X = featurise(days);
  const toHours = v => Math.max(0, Math.min(24, v * D.target_std + D.target_mean));
  return {
    rnn: toHours(rnnForward(X, D.weights.rnn)),
    lstm: toHours(lstmForward(X, D.weights.lstm)),
    persistence: days[days.length - 1].favourable_hours,
  };
}

/* ---- Page wiring (skipped when loaded under Node for parity testing) ---- */
if (typeof document !== "undefined") {
  const fmt = v => v.toFixed(2);
  document.getElementById("test-period").textContent =
    `Test period ${D.test_period.target_date_min} to ${D.test_period.target_date_max} ` +
    `(${D.test_period.n_days} days, never used in training; actual mean ` +
    `${fmt(D.test_period.actual_mean_hours)} favourable hours/day).`;

  const rows = [["LSTM", D.metrics_test.lstm], ["RNN", D.metrics_test.rnn],
                ["Persistence baseline", D.metrics_test.persistence]];
  document.querySelector("#metrics-table tbody").innerHTML = rows.map(([name, m]) =>
    `<tr><td>${name}</td><td>${fmt(m.mae_hours)}</td><td>${fmt(m.rmse_hours)}</td>` +
    `<td>${m.r2.toFixed(3)}</td><td>${(100 * m.risk_category.accuracy).toFixed(1)}%</td></tr>`).join("");

  const select = document.getElementById("preset-select");
  select.innerHTML = D.presets.map((p, i) =>
    `<option value="${i}">${p.target_date} (actual ${fmt(p.actual_favourable_hours)} h, ${p.actual_risk_category} risk)</option>`).join("");

  function render() {
    const preset = D.presets[Number(select.value)];
    const pred = predictBoth(preset.days);
    const card = (cls, label, value, err) =>
      `<div class="pred ${cls}"><div class="label">${label}</div>` +
      `<div class="value">${fmt(value)} h</div>` +
      `<div class="risk risk-${riskCategory(value).toLowerCase()}">${riskCategory(value)} risk</div>` +
      `<div class="err">${err}</div></div>`;
    document.getElementById("prediction-cards").innerHTML =
      card("actual", `Actual on ${preset.target_date}`, preset.actual_favourable_hours, "observed") +
      card("rnn", "RNN forecast", pred.rnn,
           `error ${fmt(Math.abs(pred.rnn - preset.actual_favourable_hours))} h`) +
      card("lstm", "LSTM forecast", pred.lstm,
           `error ${fmt(Math.abs(pred.lstm - preset.actual_favourable_hours))} h`) +
      card("", "Persistence", pred.persistence,
           `error ${fmt(Math.abs(pred.persistence - preset.actual_favourable_hours))} h`);
    const worst = Math.max(pred.rnn, pred.lstm);
    document.getElementById("advice").innerHTML = worst >= 6
      ? `⚠️ Forecast risk is <strong>${riskCategory(worst)}</strong>: scout potato/tomato leaves, ` +
        `and if you see suspect spots, confirm with the ` +
        `<a href="https://plant-disease-detection-dl.vercel.app" target="_blank" rel="noopener">Part A leaf-photo demo</a>.`
      : `✅ Forecast risk is <strong>Low</strong>: routine monitoring is enough. ` +
        `If symptoms appear anyway, confirm with the ` +
        `<a href="https://plant-disease-detection-dl.vercel.app" target="_blank" rel="noopener">Part A leaf-photo demo</a>.`;
    document.querySelector("#input-table tbody").innerHTML = preset.days.map(d =>
      `<tr><td>${d.date}</td><td>${fmt(d.tmin_c)}</td><td>${fmt(d.tmax_c)}</td>` +
      `<td>${fmt(d.rh_mean_pct)}</td><td>${fmt(d.hours_rh90)}</td>` +
      `<td>${fmt(d.favourable_hours)}</td><td>${fmt(d.precipitation_mm)}</td></tr>`).join("");
  }
  select.addEventListener("change", render);
  render();
}

if (typeof module !== "undefined") module.exports = { predictBoth, riskCategory };
