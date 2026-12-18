/* ==========================================================================
   WorkoutVision AI — Interactive Landing Page Logic & Offline-Safe SVG Charts
   ========================================================================== */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];
const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

let STATE = {
  overview: null,
  training: null,
  lossType: "total",
  camStream: null,
  camRunning: false,
};

// ------------------------------------------------------------------ Init
async function init() {
  bindTabs();
  bindConfidence();
  bindImageUpload();
  bindVideoUpload();
  bindWebcam();
  bindLightbox();
  bindLossChips();

  try {
    const res = await fetch("/api/overview");
    STATE.overview = await res.json();
    renderOverview(STATE.overview);

    const scenarios = STATE.overview.train_scenarios || [];
    if (scenarios.length) {
      await loadTraining(scenarios[0]);
    }
  } catch (err) {
    console.error("Gagal memuat overview:", err);
  }
}

function renderOverview(data) {
  // Device badge
  const devBadge = $("#deviceBadge");
  devBadge.textContent = data.cuda ? `GPU · ${data.device}` : "Mode CPU";
  if (data.cuda) devBadge.className = "pill pill-emerald";

  // Model selector
  const modelSel = $("#modelSelect");
  modelSel.innerHTML = (data.models || [])
    .map((m) => `<option value="${m}">${m}</option>`)
    .join("") || `<option value="">Belum ada model</option>`;

  // Training scenario selector
  const scSel = $("#trainScenarioSelect");
  scSel.innerHTML = (data.train_scenarios || [])
    .map((s) => `<option value="${s}">${s}</option>`)
    .join("");
  scSel.onchange = () => {
    loadTraining(scSel.value);
    renderEvalForScenario(scSel.value);
  };

  // Hero KPIs & Evaluation
  const evals = data.eval_summary || [];
  if (evals.length) {
    const best = [...evals].sort((a, b) => b.map50_95 - a.map50_95)[0];
    $("#kpiMap50").textContent = pct(best.map50);
    $("#kpiPrecision").textContent = pct(best.precision);
    $("#kpiRecall").textContent = pct(best.recall);
    $("#kpiFps").textContent = best.fps_gpu ? `${best.fps_gpu} FPS` : `${best.fps_cpu || "—"} FPS`;

    renderEvalForScenario(best.scenario);
    renderComparisonTable(evals);
  }

  if (data.dataset_stats) {
    renderDataset(data.dataset_stats);
  }
}

// ------------------------------------------------------------------ Training & Overfitting
async function loadTraining(scenario) {
  const res = await fetch(`/api/training/${encodeURIComponent(scenario)}`);
  if (!res.ok) return;
  STATE.training = await res.json();
  renderFitBanner(STATE.training.analysis);
  renderLossChart();
  renderMetricsChart();
}

function renderFitBanner(a) {
  const banner = $("#fitBanner");
  banner.className = "fit-banner " + (
    a.status === "overfitting" ? "fit-over" :
    a.status === "underfitting" ? "fit-under" : "fit-good"
  );
  $("#fitIcon").textContent = a.status === "good_fit" ? "✓" : "!";
  $("#fitTitle").textContent = a.title;
  $("#fitDetail").textContent = a.detail;
  $("#bestEpochVal").textContent = `Epoch ${a.best_epoch} / ${a.total_epochs}`;
  $("#finalTrainLoss").textContent = a.final_train_loss.toFixed(3);
  $("#finalValLoss").textContent = a.final_val_loss.toFixed(3);
}

function bindLossChips() {
  $$("#lossTypeChips .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("#lossTypeChips .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      STATE.lossType = btn.dataset.loss;
      renderLossChart();
    });
  });
}

function renderLossChart() {
  if (!STATE.training) return;
  const rows = STATE.training.epochs;
  const t = STATE.lossType;
  const bestEpoch = STATE.training.analysis.best_epoch;
  const mapKey = {
    total: ["train_total", "val_total"],
    box: ["train_box", "val_box"],
    cls: ["train_cls", "val_cls"],
    dfl: ["train_dfl", "val_dfl"],
  }[t];

  renderLineChart("#lossChart", rows, [
    { key: mapKey[0], label: `Train Loss (${t})`, color: "#10b981" },
    { key: mapKey[1], label: `Val Loss (${t})`, color: "#f59e0b" },
  ], { bestEpoch, yFmt: (v) => v.toFixed(2) });
}

function renderMetricsChart() {
  if (!STATE.training) return;
  const rows = STATE.training.epochs;
  const bestEpoch = STATE.training.analysis.best_epoch;
  renderLineChart("#metricsChart", rows, [
    { key: "map50", label: "mAP@0.5", color: "#10b981" },
    { key: "map50_95", label: "mAP@0.5:0.95", color: "#38bdf8" },
    { key: "precision", label: "Precision", color: "#a78bfa" },
    { key: "recall", label: "Recall", color: "#f472b6" },
  ], { bestEpoch, yMin: 0, yMax: 1.05, yFmt: (v) => `${Math.round(v * 100)}%` });
}

// Generic Offline-Safe Interactive SVG Line Chart
function renderLineChart(selector, rows, series, opts = {}) {
  const container = $(selector);
  if (!rows.length) {
    container.innerHTML = `<p class="muted">Belum ada data epoch.</p>`;
    return;
  }

  const W = 560, H = 290;
  const pad = { top: 28, right: 18, bottom: 38, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const xs = rows.map((r) => r.epoch);
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const allY = series.flatMap((s) => rows.map((r) => r[s.key]));
  const yMin = opts.yMin != null ? opts.yMin : Math.max(0, Math.min(...allY) * 0.9);
  const yMax = opts.yMax != null ? opts.yMax : Math.max(...allY) * 1.08;
  const ySpan = Math.max(yMax - yMin, 1e-6);

  const sx = (x) => pad.left + ((x - xMin) / Math.max(xMax - xMin, 1)) * plotW;
  const sy = (y) => pad.top + plotH - ((y - yMin) / ySpan) * plotH;

  // Gridlines
  let grid = "";
  const yTicks = 5;
  for (let i = 0; i <= yTicks; i++) {
    const v = yMin + (ySpan * i) / yTicks;
    const y = sy(v);
    grid += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="rgba(148,163,184,0.12)" />`;
    grid += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="10" font-family="JetBrains Mono, monospace">${opts.yFmt ? opts.yFmt(v) : v.toFixed(2)}</text>`;
  }

  const xTicks = 5;
  for (let i = 0; i <= xTicks; i++) {
    const ep = Math.round(xMin + ((xMax - xMin) * i) / xTicks);
    const x = sx(ep);
    grid += `<text x="${x}" y="${H - 12}" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="JetBrains Mono, monospace">Ep ${ep}</text>`;
  }

  // Best epoch vertical dashed line
  let bestLine = "";
  if (opts.bestEpoch != null) {
    const bx = sx(opts.bestEpoch);
    bestLine = `
      <line x1="${bx}" y1="${pad.top}" x2="${bx}" y2="${pad.top + plotH}" stroke="#38bdf8" stroke-dasharray="4 4" stroke-width="1.3" opacity="0.8"/>
      <text x="${Math.min(bx - 4, W - 75)}" y="${pad.top + 12}" fill="#7dd3fc" font-size="10" font-weight="700" font-family="JetBrains Mono, monospace">Best #${opts.bestEpoch}</text>
    `;
  }

  // Paths
  const paths = series.map((s) => {
    const d = rows.map((r, i) => `${i === 0 ? "M" : "L"}${sx(r.epoch).toFixed(1)},${sy(r[s.key]).toFixed(1)}`).join(" ");
    return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>`;
  }).join("");

  // Legend
  const legend = series.map((s, i) => `
    <g transform="translate(${pad.left + i * 124}, 12)">
      <rect width="10" height="10" rx="3" fill="${s.color}" y="-8"/>
      <text x="15" y="0" fill="#cbd5e1" font-size="10.5" font-weight="600">${s.label}</text>
    </g>
  `).join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">
      ${legend}
      ${grid}
      ${bestLine}
      ${paths}
      <line class="hover-line" x1="0" y1="${pad.top}" x2="0" y2="${pad.top + plotH}" stroke="rgba(248,250,252,0.35)" stroke-dasharray="3 3" visibility="hidden"/>
      <rect class="hover-zone" x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair"/>
    </svg>
  `;

  // Interactive hover tooltip
  const svg = container.querySelector("svg");
  const hoverLine = svg.querySelector(".hover-line");
  const zone = svg.querySelector(".hover-zone");
  const tooltip = $("#chartTooltip");

  zone.addEventListener("mousemove", (e) => {
    const rect = svg.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * W;
    const frac = Math.max(0, Math.min(1, (relX - pad.left) / plotW));
    const idx = Math.round(frac * (rows.length - 1));
    const row = rows[idx];
    const xPos = sx(row.epoch);
    hoverLine.setAttribute("x1", xPos);
    hoverLine.setAttribute("x2", xPos);
    hoverLine.setAttribute("visibility", "visible");

    const lines = series.map((s) =>
      `<div style="color:${s.color}">${s.label}: <strong>${opts.yFmt ? opts.yFmt(row[s.key]) : row[s.key].toFixed(4)}</strong></div>`
    ).join("");
    tooltip.innerHTML = `<div style="margin-bottom:4px;color:#fff"><strong>Epoch ${row.epoch}</strong></div>${lines}`;
    tooltip.style.left = `${Math.min(e.clientX + 16, window.innerWidth - 220)}px`;
    tooltip.style.top = `${e.clientY - 12}px`;
    tooltip.classList.remove("hidden");
  });

  zone.addEventListener("mouseleave", () => {
    hoverLine.setAttribute("visibility", "hidden");
    tooltip.classList.add("hidden");
  });
}

// ------------------------------------------------------------------ Evaluation
function renderEvalForScenario(scenario) {
  const evals = STATE.overview?.eval_summary || [];
  const item = evals.find((e) => e.scenario === scenario) || evals[0];
  if (!item) return;

  // Metric tiles
  const tiles = [
    ["Precision", pct(item.precision)],
    ["Recall", pct(item.recall)],
    ["F1-Score", pct(item.f1)],
    ["mAP@0.5", pct(item.map50)],
    ["mAP@0.5:0.95", pct(item.map50_95)],
    ["Inferensi", `${item.inference_ms} ms`],
  ];
  $("#evalMetricsRow").innerHTML = tiles
    .map(([l, v]) => `<div class="metric-tile"><span>${l}</span><strong>${v}</strong></div>`)
    .join("");

  // Per-class bars
  const pc = item.per_class || {};
  $("#perClassWrap").innerHTML = Object.entries(pc).map(([cls, m]) => {
    const color = cls === "pushup" ? "#10b981" : "#38bdf8";
    const metrics = [
      ["Precision", m.precision],
      ["Recall", m.recall],
      ["mAP@0.5", m.map50],
      ["mAP@0.5:0.95", m.map50_95],
    ];
    return `
      <div class="class-block">
        <div class="class-block-head">
          <span class="det-badge ${cls === "pushup" ? "det-pushup" : "det-squat"}">${cls}</span>
          <span class="pill ${cls === "pushup" ? "pill-emerald" : "pill-cyan"}">F1 ${pct(m.f1)}</span>
        </div>
        ${metrics.map(([name, val]) => `
          <div class="bar-row">
            <div class="bar-meta"><span>${name}</span><strong>${pct(val)}</strong></div>
            <div class="bar-track"><div class="bar-fill" style="width:${(val * 100).toFixed(1)}%;background:${color}"></div></div>
          </div>
        `).join("")}
      </div>
    `;
  }).join("");

  // Confusion Matrix
  if (item.confusion_matrix && item.confusion_labels) {
    const labels = item.confusion_labels;
    const mat = item.confusion_matrix;
    const maxVal = Math.max(1, ...mat.flat());
    const header = `<tr><th>Pred \\ Aktual</th>${labels.map((l) => `<th>${l}</th>`).join("")}</tr>`;
    const body = mat.map((row, i) => `
      <tr>
        <th>${labels[i]}</th>
        ${row.map((val, j) => {
          const alpha = (0.12 + (val / maxVal) * 0.68).toFixed(2);
          const bg = i === j ? `rgba(16, 185, 129, ${alpha})` : val > 0 ? `rgba(244, 63, 94, ${Math.min(0.65, alpha)})` : `rgba(15, 23, 42, 0.5)`;
          return `<td class="cm-cell" style="background:${bg}">${Math.round(val)}</td>`;
        }).join("")}
      </tr>
    `).join("");
    $("#cmWrap").innerHTML = `<table class="cm-table"><thead>${header}</thead><tbody>${body}</tbody></table>`;
  }

  // Plot gallery
  const plots = STATE.overview?.eval_plots?.[item.scenario] || [];
  $("#plotGallery").innerHTML = plots.map((p) => `
    <div class="plot-card" data-src="/eval-assets/${p.file}" data-label="${p.label}">
      <img src="/eval-assets/${p.file}" alt="${p.label}" loading="lazy" />
      <span>${p.label}</span>
    </div>
  `).join("") || `<p class="muted">Belum ada gambar kurva evaluasi.</p>`;

  $$("#plotGallery .plot-card").forEach((card) => {
    card.addEventListener("click", () => openLightbox(card.dataset.src, card.dataset.label));
  });
}

function renderComparisonTable(evals) {
  $("#comparisonTable tbody").innerHTML = evals.map((e) => `
    <tr>
      <td>${e.scenario}</td>
      <td>${pct(e.precision)}</td>
      <td>${pct(e.recall)}</td>
      <td>${pct(e.f1)}</td>
      <td>${pct(e.map50)}</td>
      <td><strong>${pct(e.map50_95)}</strong></td>
      <td>${e.inference_ms} ms</td>
      <td>${e.fps_gpu ? `${e.fps_gpu} FPS` : "—"}</td>
      <td>${e.fps_cpu ? `${e.fps_cpu} FPS` : "—"}</td>
    </tr>
  `).join("");
}

// ------------------------------------------------------------------ Dataset
function renderDataset(stats) {
  const splits = ["train", "val", "test"];
  const splitData = splits.map((s) => ({
    name: s.toUpperCase(),
    pushup: stats.per_split?.[s]?.pushup || 0,
    squat: stats.per_split?.[s]?.squat || 0,
  }));

  // Grouped SVG bar chart
  const W = 500, H = 240;
  const pad = { top: 28, right: 16, bottom: 34, left: 42 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const maxY = Math.max(10, ...splitData.flatMap((d) => [d.pushup, d.squat])) * 1.15;

  const sy = (v) => pad.top + plotH - (v / maxY) * plotH;
  const groupW = plotW / splitData.length;
  const barW = Math.min(44, groupW * 0.28);

  let bars = "";
  splitData.forEach((d, i) => {
    const cx = pad.left + groupW * i + groupW / 2;
    const h1 = plotH - (sy(d.pushup) - pad.top);
    const h2 = plotH - (sy(d.squat) - pad.top);
    bars += `
      <rect x="${cx - barW - 4}" y="${sy(d.pushup)}" width="${barW}" height="${h1}" rx="6" fill="#10b981"/>
      <text x="${cx - barW / 2 - 4}" y="${sy(d.pushup) - 6}" text-anchor="middle" fill="#6ee7b7" font-size="11" font-family="JetBrains Mono, monospace">${d.pushup}</text>
      <rect x="${cx + 4}" y="${sy(d.squat)}" width="${barW}" height="${h2}" rx="6" fill="#38bdf8"/>
      <text x="${cx + barW / 2 + 4}" y="${sy(d.squat) - 6}" text-anchor="middle" fill="#7dd3fc" font-size="11" font-family="JetBrains Mono, monospace">${d.squat}</text>
      <text x="${cx}" y="${H - 10}" text-anchor="middle" fill="#cbd5e1" font-size="11.5" font-weight="700">${d.name}</text>
    `;
  });

  $("#datasetChart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <g transform="translate(${pad.left}, 14)">
        <rect width="10" height="10" rx="3" fill="#10b981" y="-8"/><text x="15" y="0" fill="#cbd5e1" font-size="11" font-weight="600">Push-Up</text>
        <rect x="90" width="10" height="10" rx="3" fill="#38bdf8" y="-8"/><text x="105" y="0" fill="#cbd5e1" font-size="11" font-weight="600">Squat</text>
      </g>
      <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="rgba(148,163,184,0.22)"/>
      ${bars}
    </svg>
  `;

  const totalImages = splits.reduce((a, s) => a + (stats.per_split?.[s]?.images || 0), 0);
  const totalPush = splits.reduce((a, s) => a + (stats.per_split?.[s]?.pushup || 0), 0);
  const totalSquat = splits.reduce((a, s) => a + (stats.per_split?.[s]?.squat || 0), 0);
  const sources = Object.entries(stats.per_source || {})
    .map(([k, v]) => `${k}: ${v.images}`)
    .join(" · ");

  $("#datasetSummaryCards").innerHTML = `
    <div class="ds-card"><span>Total Gambar</span><strong>${totalImages}</strong><small>${sources || "Dataset final"}</small></div>
    <div class="ds-card"><span>Kelas Push-Up</span><strong style="color:#10b981">${totalPush}</strong><small>${((totalPush / Math.max(totalPush + totalSquat, 1)) * 100).toFixed(1)}% dari total label</small></div>
    <div class="ds-card"><span>Kelas Squat</span><strong style="color:#38bdf8">${totalSquat}</strong><small>${((totalSquat / Math.max(totalPush + totalSquat, 1)) * 100).toFixed(1)}% dari total label</small></div>
    <div class="ds-card"><span>Rasio Split</span><strong>70 / 20 / 10</strong><small>Train ${stats.per_split?.train?.images || 0} · Val ${stats.per_split?.val?.images || 0} · Test ${stats.per_split?.test?.images || 0}</small></div>
  `;
}

// ------------------------------------------------------------------ Demo Tabs & Controls
function bindTabs() {
  $$(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$(".seg-btn").forEach((b) => b.classList.remove("active"));
      $$(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`#tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab !== "webcam" && STATE.camRunning) stopWebcam();
    });
  });
}

function bindConfidence() {
  const slider = $("#confSlider");
  slider.addEventListener("input", () => {
    $("#confVal").textContent = `${Math.round(parseFloat(slider.value) * 100)}%`;
  });
}

// ------------------------------------------------------------------ Image Prediction
function bindImageUpload() {
  const drop = $("#imgDropzone");
  const input = $("#imgInput");
  drop.addEventListener("click", () => input.click());
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragover"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("dragover");
    if (e.dataTransfer.files[0]) predictImage(e.dataTransfer.files[0]);
  });
  input.addEventListener("change", () => {
    if (input.files[0]) predictImage(input.files[0]);
  });
}

async function predictImage(file) {
  $("#imgLoading").classList.remove("hidden");
  $("#imgResultWrap").classList.add("hidden");

  const fd = new FormData();
  fd.append("file", file);
  fd.append("conf", $("#confSlider").value);
  fd.append("model", $("#modelSelect").value);

  try {
    const res = await fetch("/api/predict/image", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Gagal memproses gambar.");

    $("#imgResult").src = data.image_base64;
    $("#imgDownload").href = data.image_base64;
    $("#imgSpeed").textContent = `${data.inference_ms} ms`;

    const list = $("#imgDetList");
    if (!data.detections.length) {
      list.innerHTML = `<div class="det-item"><span class="muted">Tidak ada gerakan push-up / squat terdeteksi (coba turunkan confidence).</span></div>`;
    } else {
      list.innerHTML = data.detections.map((d) => `
        <div class="det-item">
          <span class="det-badge ${d.label === "pushup" ? "det-pushup" : "det-squat"}">${d.label}</span>
          <span class="det-conf">${(d.confidence * 100).toFixed(1)}%</span>
        </div>
      `).join("");
    }
    $("#imgResultWrap").classList.remove("hidden");
  } catch (err) {
    alert(err.message);
  } finally {
    $("#imgLoading").classList.add("hidden");
  }
}

// ------------------------------------------------------------------ Video Prediction
function bindVideoUpload() {
  const drop = $("#vidDropzone");
  const input = $("#vidInput");
  drop.addEventListener("click", () => input.click());
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragover"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("dragover");
    if (e.dataTransfer.files[0]) predictVideo(e.dataTransfer.files[0]);
  });
  input.addEventListener("change", () => {
    if (input.files[0]) predictVideo(input.files[0]);
  });
}

async function predictVideo(file) {
  $("#vidLoading").classList.remove("hidden");
  $("#vidResultWrap").classList.add("hidden");
  $("#vidProgressBar").style.width = "4%";
  $("#vidProgressText").textContent = "Mengunggah video ke server lokal...";

  const fd = new FormData();
  fd.append("file", file);
  fd.append("conf", $("#confSlider").value);
  fd.append("model", $("#modelSelect").value);

  try {
    const res = await fetch("/api/predict/video", { method: "POST", body: fd });
    const startData = await res.json();
    if (!res.ok) throw new Error(startData.error || "Gagal memulai proses video.");

    const jobId = startData.job_id;
    let data = null;
    while (true) {
      await new Promise((r) => setTimeout(r, 400));
      const stRes = await fetch(`/api/video-status/${jobId}`);
      const st = await stRes.json();
      if (!stRes.ok || st.status === "error") {
        throw new Error(st.error || "Gagal memproses video.");
      }

      const p = st.progress || 0;
      $("#vidProgressBar").style.width = `${Math.max(5, p)}%`;
      const tot = st.total_frames ? ` / ${st.total_frames}` : "";
      const fpsInfo = st.avg_fps ? ` · ${st.avg_fps} FPS` : "";
      $("#vidProgressText").textContent = `Memproses video: ${p}% (${st.processed || 0}${tot} frame${fpsInfo})`;

      if (st.status === "done") {
        data = st;
        break;
      }
    }

    $("#vidResult").src = data.video_url;
    $("#vidDownload").href = data.video_url;
    $("#vidDownload").download = data.filename;
    $("#vidFps").textContent = `${data.avg_fps} FPS`;

    $("#vidStats").innerHTML = `
      <div class="det-item"><span>Total Frame Diproses</span><strong>${data.frames}</strong></div>
      <div class="det-item"><span class="det-badge det-pushup">Frame Push-Up</span><strong>${data.class_frames.pushup || 0}</strong></div>
      <div class="det-item"><span class="det-badge det-squat">Frame Squat</span><strong>${data.class_frames.squat || 0}</strong></div>
    `;
    $("#vidResultWrap").classList.remove("hidden");
  } catch (err) {
    alert(err.message);
  } finally {
    $("#vidLoading").classList.add("hidden");
  }
}

// ------------------------------------------------------------------ Webcam Real-Time
function bindWebcam() {
  $("#btnStartCam").addEventListener("click", startWebcam);
  $("#btnStopCam").addEventListener("click", stopWebcam);
}

async function startWebcam() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 540 } },
      audio: false,
    });
    STATE.camStream = stream;
    STATE.camRunning = true;

    const video = $("#camVideo");
    video.srcObject = stream;
    await video.play();

    $("#camPlaceholder").classList.add("hidden");
    $("#btnStartCam").classList.add("hidden");
    $("#btnStopCam").classList.remove("hidden");
    $("#camStatus").textContent = "LIVE · Mendeteksi";
    $("#camStatus").className = "pill pill-emerald";
    $("#camFps").classList.remove("hidden");

    runWebcamLoop();
  } catch (err) {
    alert("Tidak dapat mengakses kamera: " + err.message);
  }
}

function stopWebcam() {
  STATE.camRunning = false;
  if (STATE.camStream) {
    STATE.camStream.getTracks().forEach((t) => t.stop());
    STATE.camStream = null;
  }
  const canvas = $("#camCanvas");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  $("#camVideo").srcObject = null;
  $("#camPlaceholder").classList.remove("hidden");
  $("#btnStartCam").classList.remove("hidden");
  $("#btnStopCam").classList.add("hidden");
  $("#camStatus").textContent = "Kamera Mati";
  $("#camStatus").className = "pill pill-subtle";
  $("#camFps").classList.add("hidden");
  $("#camLiveLabel").textContent = "Menunggu deteksi...";
}

async function runWebcamLoop() {
  const video = $("#camVideo");
  const canvas = $("#camCanvas");
  const ctx = canvas.getContext("2d");
  const capture = document.createElement("canvas");
  const capCtx = capture.getContext("2d");

  let lastDets = [];
  let lastSeenAt = 0;
  const HOLD_MS = 450; // tahan kotak sebentar agar tidak berkedip saat 1-2 frame blur

  while (STATE.camRunning) {
    if (video.readyState < 2 || !video.videoWidth) {
      await new Promise((r) => setTimeout(r, 80));
      continue;
    }

    const t0 = performance.now();
    capture.width = 640;
    capture.height = Math.round((video.videoHeight / video.videoWidth) * 640);
    capCtx.drawImage(video, 0, 0, capture.width, capture.height);

    const blob = await new Promise((resolve) => capture.toBlob(resolve, "image/jpeg", 0.82));
    if (!blob || !STATE.camRunning) break;

    const conf = $("#confSlider").value;
    const model = encodeURIComponent($("#modelSelect").value);
    try {
      const res = await fetch(`/api/predict/frame?conf=${conf}&model=${model}`, {
        method: "POST",
        body: blob,
      });
      const data = await res.json();
      if (!STATE.camRunning) break;

      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const now = performance.now();
      const fresh = data.detections || [];
      if (fresh.length) {
        lastDets = fresh;
        lastSeenAt = now;
      }
      const dets = fresh.length ? fresh : (now - lastSeenAt <= HOLD_MS ? lastDets : []);
      const faded = !fresh.length && dets.length > 0;

      ctx.globalAlpha = faded ? 0.65 : 1.0;
      dets.forEach((d) => {
        const [nx1, ny1, nx2, ny2] = d.bbox_norm;
        const x = nx1 * canvas.width, y = ny1 * canvas.height;
        const w = (nx2 - nx1) * canvas.width, h = (ny2 - ny1) * canvas.height;
        const color = d.label === "pushup" ? "#10b981" : "#38bdf8";

        ctx.strokeStyle = color;
        ctx.lineWidth = 4;
        ctx.strokeRect(x, y, w, h);

        const text = `${d.label.toUpperCase()} ${(d.confidence * 100).toFixed(0)}%`;
        ctx.font = "700 18px 'JetBrains Mono', monospace";
        const tw = ctx.measureText(text).width + 18;
        const ty = Math.max(0, y - 30);
        ctx.fillStyle = color;
        ctx.fillRect(x, ty, tw, 28);
        ctx.fillStyle = "#070b14";
        ctx.fillText(text, x + 9, ty + 20);
      });
      ctx.globalAlpha = 1.0;

      const fps = 1000 / Math.max(performance.now() - t0, 1);
      $("#camFps").textContent = `${fps.toFixed(1)} FPS`;
      $("#camLiveLabel").textContent = dets.length
        ? `Terdeteksi: ${dets.map((d) => `${d.label.toUpperCase()} (${(d.confidence * 100).toFixed(0)}%)`).join(", ")}`
        : "Tidak ada gerakan terdeteksi";
    } catch {
      await new Promise((r) => setTimeout(r, 200));
    }
  }
}

// ------------------------------------------------------------------ Lightbox
function bindLightbox() {
  const lb = $("#lightbox");
  $("#lightboxClose").addEventListener("click", () => lb.classList.add("hidden"));
  lb.addEventListener("click", (e) => { if (e.target === lb) lb.classList.add("hidden"); });
}

function openLightbox(src, caption) {
  $("#lightboxImg").src = src;
  $("#lightboxCaption").textContent = caption;
  $("#lightbox").classList.remove("hidden");
}

document.addEventListener("DOMContentLoaded", init);
