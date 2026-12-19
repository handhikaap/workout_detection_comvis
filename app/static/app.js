/* ==========================================================================
   WorkoutVision AI — Interactive Landing Page Logic & Offline-Safe SVG Charts
   ========================================================================== */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];
const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
const normLabel = (lbl) => String(lbl || "").toLowerCase().replace(/[^a-z0-9]/g, "");
const esc = (s) => String(s ?? "")
  .replace(/&/g, "&amp;")
  .replace(/</g, "&lt;")
  .replace(/>/g, "&gt;")
  .replace(/"/g, "&quot;");

const labelColor = (lbl) => {
  const c = normLabel(lbl);
  if (c === "pushup") return "#10b981";
  if (c === "squat") return "#38bdf8";
  return "#a78bfa";
};

const badgeClass = (lbl) => {
  const c = normLabel(lbl);
  if (c === "pushup") return "det-pushup";
  if (c === "squat") return "det-squat";
  return "det-other";
};

const PLANNED_SCENARIOS = [
  { scenario: "s1_yolo11n", note: "Baseline (YOLO11n, 100 ep)" },
  { scenario: "s1_yolo11s", note: "Arsitektur lebih besar (YOLO11s)" },
  { scenario: "s2_epoch50", note: "Banding epoch (50 ep)" },
  { scenario: "s3_tanpa_primer", note: "Tanpa data primer tim" },
  { scenario: "s4_tanpa_augmentasi", note: "Tanpa augmentasi data" },
];

let STATE = {
  overview: null,
  training: null,
  trainingCache: {},
  lossType: "total",
  ovLossType: "total",
  ovMode: "val",
  barAccMetric: "map50",
  barSpeedMetric: "fps_gpu",
  camStream: null,
  camRunning: false,
  camRunId: 0,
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
  bindOverlayControls();
  bindBarChips();
  bindAbCompare();

  try {
    const res = await fetch("/api/overview");
    STATE.overview = await res.json();
    renderOverview(STATE.overview);

    const scenarios = STATE.overview.train_scenarios || [];
    if (scenarios.length) {
      await loadTraining(scenarios[0]);
      await renderOverlaySection();
    }
    await renderAbCompareTable();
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
  const models = data.models || [];
  const modelOpts = models.length
    ? models.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("")
    : `<option value="">Belum ada model</option>`;

  $("#modelSelect").innerHTML = modelOpts;

  // Training scenario selectors
  const scenarios = data.train_scenarios || [];
  const scOpts = scenarios.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
  const scSel = $("#trainScenarioSelect");
  scSel.innerHTML = scOpts;
  scSel.onchange = () => {
    loadTraining(scSel.value);
    renderEvalForScenario(scSel.value);
  };

  $("#ovScenarioA").innerHTML = scOpts || `<option value="">Belum ada data</option>`;
  $("#ovScenarioB").innerHTML = `<option value="">— Tidak dipilih —</option>${scOpts}`;
  if (scenarios.length >= 2) {
    $("#ovScenarioA").value = scenarios[0];
    $("#ovScenarioB").value = scenarios[1];
  } else if (scenarios.length === 1) {
    $("#ovScenarioA").value = scenarios[0];
    $("#ovScenarioB").value = "";
  }

  // Dropdown Perbandingan Langsung 2 Skenario (A vs B)
  const abList = [...new Set([
    ...(data.eval_summary || []).map((e) => e.scenario),
    ...scenarios,
  ])];
  const abOpts = abList.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
  const abA = $("#abSelectA");
  const abB = $("#abSelectB");
  if (abA && abB) {
    abA.innerHTML = abOpts || `<option value="">Belum ada data</option>`;
    abB.innerHTML = `<option value="">— Belum dipilih —</option>${abOpts}`;
    if (abList.length >= 2) {
      abA.value = abList[0];
      abB.value = abList[1];
    } else if (abList.length === 1) {
      abA.value = abList[0];
      abB.value = "";
    }
  }

  // Hero KPIs & Evaluation
  const evals = data.eval_summary || [];
  if (evals.length) {
    const best = [...evals].sort((a, b) => (b.map50_95 || 0) - (a.map50_95 || 0))[0];
    $("#kpiMap50").textContent = pct(best.map50);
    $("#kpiPrecision").textContent = pct(best.precision);
    $("#kpiRecall").textContent = pct(best.recall);
    $("#kpiFps").textContent = best.fps_gpu ? `${best.fps_gpu} FPS` : `${best.fps_cpu || "—"} FPS`;

    renderEvalForScenario(best.scenario);
    renderScenarioBarChart();
    renderComparisonTable(evals);
  } else {
    renderScenarioBarChart();
    renderComparisonTable([]);
    renderClassCompareTable(null);
  }

  if (data.dataset_stats) {
    renderDataset(data.dataset_stats);
  }
}

// ------------------------------------------------------------------ Training & Overfitting
async function fetchTrainingData(scenario) {
  if (!scenario) return null;
  if (STATE.trainingCache[scenario]) return STATE.trainingCache[scenario];
  const res = await fetch(`/api/training/${encodeURIComponent(scenario)}`);
  if (!res.ok) return null;
  const data = await res.json();
  STATE.trainingCache[scenario] = data;
  return data;
}

async function loadTraining(scenario) {
  const data = await fetchTrainingData(scenario);
  if (!data) return;
  STATE.training = data;
  renderFitBanner(data.analysis);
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

  let bestLine = "";
  if (opts.bestEpoch != null) {
    const bx = sx(opts.bestEpoch);
    bestLine = `
      <line x1="${bx}" y1="${pad.top}" x2="${bx}" y2="${pad.top + plotH}" stroke="#38bdf8" stroke-dasharray="4 4" stroke-width="1.3" opacity="0.8"/>
      <text x="${Math.min(bx - 4, W - 75)}" y="${pad.top + 12}" fill="#7dd3fc" font-size="10" font-weight="700" font-family="JetBrains Mono, monospace">Best #${opts.bestEpoch}</text>
    `;
  }

  const paths = series.map((s) => {
    const d = rows.map((r, i) => `${i === 0 ? "M" : "L"}${sx(r.epoch).toFixed(1)},${sy(r[s.key]).toFixed(1)}`).join(" ");
    return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>`;
  }).join("");

  const legend = series.map((s, i) => `
    <g transform="translate(${pad.left + i * 124}, 12)">
      <rect width="10" height="10" rx="3" fill="${s.color}" y="-8"/>
      <text x="15" y="0" fill="#cbd5e1" font-size="10.5" font-weight="600">${esc(s.label)}</text>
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
      `<div style="color:${s.color}">${esc(s.label)}: <strong>${opts.yFmt ? opts.yFmt(row[s.key]) : row[s.key].toFixed(4)}</strong></div>`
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

// ------------------------------------------------------------------ Overlay Loss (2 Skenario)
function bindOverlayControls() {
  $("#ovScenarioA").addEventListener("change", renderOverlaySection);
  $("#ovScenarioB").addEventListener("change", renderOverlaySection);

  $$("#ovLossChips .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("#ovLossChips .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      STATE.ovLossType = btn.dataset.loss;
      renderOverlaySection();
    });
  });

  $$("#ovModeChips .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("#ovModeChips .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      STATE.ovMode = btn.dataset.mode;
      renderOverlaySection();
    });
  });
}

async function renderOverlaySection() {
  const scA = $("#ovScenarioA").value;
  const scB = $("#ovScenarioB").value;
  const notice = $("#ovNotice");
  const container = $("#overlayLossChart");
  const legendEl = $("#ovLegend");
  const sumEl = $("#ovSummary");

  if (!scA) {
    container.innerHTML = `<p class="muted">Belum ada data log training (<code>runs/train/*/results.csv</code>).</p>`;
    legendEl.innerHTML = "";
    sumEl.innerHTML = "";
    return;
  }

  const [dataA, dataB] = await Promise.all([
    fetchTrainingData(scA),
    scB ? fetchTrainingData(scB) : Promise.resolve(null),
  ]);
  if (!dataA) return;

  const scenariosCount = (STATE.overview?.train_scenarios || []).length;
  if (!dataB) {
    notice.textContent = scenariosCount < 2
      ? "Saat ini baru 1 log training tersedia di runs/train/. Setelah skenario pembanding (mis. s1_yolo11s, s2_epoch50, s3_tanpa_primer, s4_tanpa_augmentasi) selesai dilatih, pilih di dropdown Skenario B untuk meng-overlay keduanya."
      : "Pilih Skenario B di dropdown kanan atas untuk membandingkan 2 kurva loss dalam 1 grafik.";
    notice.classList.remove("hidden");
  } else if (scA === scB) {
    notice.textContent = "Skenario A dan B sama — garis akan berimpit. Pilih dua skenario berbeda agar perbandingan terlihat.";
    notice.classList.remove("hidden");
  } else {
    notice.classList.add("hidden");
  }

  const t = STATE.ovLossType;
  const mode = STATE.ovMode;
  const keyMap = {
    total: ["train_total", "val_total"],
    box: ["train_box", "val_box"],
    cls: ["train_cls", "val_cls"],
    dfl: ["train_dfl", "val_dfl"],
  }[t];

  const series = [];
  if (mode === "val" || mode === "both") {
    series.push({ data: dataA, name: scA, key: keyMap[1], label: `${scA} — Val (${t})`, color: "#10b981", dash: "" });
  }
  if (mode === "train" || mode === "both") {
    series.push({
      data: dataA, name: scA, key: keyMap[0], label: `${scA} — Train (${t})`,
      color: mode === "both" ? "#6ee7b7" : "#10b981", dash: mode === "both" ? "5 4" : "",
    });
  }
  if (dataB) {
    if (mode === "val" || mode === "both") {
      series.push({ data: dataB, name: scB, key: keyMap[1], label: `${scB} — Val (${t})`, color: "#38bdf8", dash: "" });
    }
    if (mode === "train" || mode === "both") {
      series.push({
        data: dataB, name: scB, key: keyMap[0], label: `${scB} — Train (${t})`,
        color: mode === "both" ? "#f59e0b" : "#38bdf8", dash: mode === "both" ? "5 4" : "",
      });
    }
  }

  legendEl.innerHTML = series.map((s) => `
    <span class="legend-item">
      <span class="legend-line ${s.dash ? "legend-dash" : ""}" style="border-color:${s.color}"></span>
      ${esc(s.label)}
    </span>
  `).join("");

  const allRows = series.flatMap((s) => s.data.epochs);
  const allEpochs = allRows.map((r) => r.epoch);
  const xMin = Math.min(...allEpochs);
  const xMax = Math.max(...allEpochs);
  const allY = series.flatMap((s) => s.data.epochs.map((r) => r[s.key]));
  const yMin = Math.max(0, Math.min(...allY) * 0.9);
  const yMax = Math.max(...allY) * 1.08;
  const ySpan = Math.max(yMax - yMin, 1e-6);

  const W = 760, H = 290;
  const pad = { top: 20, right: 20, bottom: 38, left: 50 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const sx = (x) => pad.left + ((x - xMin) / Math.max(xMax - xMin, 1)) * plotW;
  const sy = (y) => pad.top + plotH - ((y - yMin) / ySpan) * plotH;

  let grid = "";
  for (let i = 0; i <= 5; i++) {
    const v = yMin + (ySpan * i) / 5;
    const y = sy(v);
    grid += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="rgba(148,163,184,0.12)" />`;
    grid += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#94a3b8" font-size="10.5" font-family="JetBrains Mono, monospace">${v.toFixed(2)}</text>`;
  }
  for (let i = 0; i <= 5; i++) {
    const ep = Math.round(xMin + ((xMax - xMin) * i) / 5);
    const x = sx(ep);
    grid += `<text x="${x}" y="${H - 12}" text-anchor="middle" fill="#94a3b8" font-size="10.5" font-family="JetBrains Mono, monospace">Ep ${ep}</text>`;
  }

  let bestLines = "";
  const bestA = dataA.analysis.best_epoch;
  bestLines += `
    <line x1="${sx(bestA)}" y1="${pad.top}" x2="${sx(bestA)}" y2="${pad.top + plotH}" stroke="#10b981" stroke-dasharray="3 4" stroke-width="1.2" opacity="0.65"/>
    <text x="${Math.min(sx(bestA) - 4, W - 75)}" y="${pad.top + 12}" fill="#6ee7b7" font-size="9.5" font-weight="700" font-family="JetBrains Mono, monospace" text-anchor="end">A #${bestA}</text>
  `;
  if (dataB && scA !== scB) {
    const bestB = dataB.analysis.best_epoch;
    bestLines += `
      <line x1="${sx(bestB)}" y1="${pad.top}" x2="${sx(bestB)}" y2="${pad.top + plotH}" stroke="#38bdf8" stroke-dasharray="3 4" stroke-width="1.2" opacity="0.65"/>
      <text x="${Math.min(sx(bestB) + 4, W - 52)}" y="${pad.top + 24}" fill="#7dd3fc" font-size="9.5" font-weight="700" font-family="JetBrains Mono, monospace">B #${bestB}</text>
    `;
  }

  const paths = series.map((s) => {
    const d = s.data.epochs
      .map((r, i) => `${i === 0 ? "M" : "L"}${sx(r.epoch).toFixed(1)},${sy(r[s.key]).toFixed(1)}`)
      .join(" ");
    const dashAttr = s.dash ? `stroke-dasharray="${s.dash}"` : "";
    return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.3" ${dashAttr} stroke-linecap="round" stroke-linejoin="round"/>`;
  }).join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">
      ${grid}
      ${bestLines}
      ${paths}
      <line class="hover-line" x1="0" y1="${pad.top}" x2="0" y2="${pad.top + plotH}" stroke="rgba(248,250,252,0.35)" stroke-dasharray="3 3" visibility="hidden"/>
      <rect class="hover-zone" x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair"/>
    </svg>
  `;

  const svg = container.querySelector("svg");
  const hoverLine = svg.querySelector(".hover-line");
  const zone = svg.querySelector(".hover-zone");
  const tooltip = $("#chartTooltip");

  const findRow = (rows, ep) => {
    if (!rows.length) return null;
    if (ep > rows[rows.length - 1].epoch || ep < rows[0].epoch) return null;
    let best = rows[0];
    let diff = Math.abs(rows[0].epoch - ep);
    for (const r of rows) {
      const d = Math.abs(r.epoch - ep);
      if (d < diff) { best = r; diff = d; }
    }
    return best;
  };

  zone.addEventListener("mousemove", (e) => {
    const rect = svg.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * W;
    const frac = Math.max(0, Math.min(1, (relX - pad.left) / plotW));
    const targetEp = Math.round(xMin + frac * (xMax - xMin));
    const xPos = sx(targetEp);
    hoverLine.setAttribute("x1", xPos);
    hoverLine.setAttribute("x2", xPos);
    hoverLine.setAttribute("visibility", "visible");

    const lines = series.map((s) => {
      const row = findRow(s.data.epochs, targetEp);
      const val = row ? row[s.key].toFixed(4) : "—";
      return `<div style="color:${s.color}">${esc(s.label)}: <strong>${val}</strong></div>`;
    }).join("");
    tooltip.innerHTML = `<div style="margin-bottom:4px;color:#fff"><strong>Epoch ${targetEp}</strong></div>${lines}`;
    tooltip.style.left = `${Math.min(e.clientX + 16, window.innerWidth - 260)}px`;
    tooltip.style.top = `${e.clientY - 12}px`;
    tooltip.classList.remove("hidden");
  });

  zone.addEventListener("mouseleave", () => {
    hoverLine.setAttribute("visibility", "hidden");
    tooltip.classList.add("hidden");
  });

  // Mini summary cards under overlay
  const buildCard = (tag, name, data, color) => {
    const a = data.analysis;
    return `
      <div class="ov-card" style="border-top:2px solid ${color}">
        <div class="ov-card-head">
          <strong style="color:${color}">${tag}: ${esc(name)}</strong>
          <span class="pill ${a.status === "good_fit" ? "pill-emerald" : "pill-subtle"}">${esc(a.status.replace("_", " ").toUpperCase())}</span>
        </div>
        <div class="ov-card-stats">
          <span>Best Ep: <strong>#${a.best_epoch}/${a.total_epochs}</strong></span>
          <span>mAP@0.5:0.95: <strong>${pct(a.best_map50_95)}</strong></span>
          <span>Train Akhir: <strong>${a.final_train_loss.toFixed(3)}</strong></span>
          <span>Val Akhir: <strong>${a.final_val_loss.toFixed(3)}</strong></span>
        </div>
      </div>
    `;
  };

  sumEl.innerHTML = buildCard("A", scA, dataA, "#10b981") + (dataB ? buildCard("B", scB, dataB, "#38bdf8") : "");
}

// ------------------------------------------------------------------ Evaluation
function renderEvalForScenario(scenario) {
  const evals = STATE.overview?.eval_summary || [];
  const item = evals.find((e) => e.scenario === scenario) || evals[0];
  if (!item) return;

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

  const pc = item.per_class || {};
  $("#perClassWrap").innerHTML = Object.entries(pc).map(([cls, m]) => {
    const color = labelColor(cls);
    const metrics = [
      ["Precision", m.precision],
      ["Recall", m.recall],
      ["mAP@0.5", m.map50],
      ["mAP@0.5:0.95", m.map50_95],
    ];
    return `
      <div class="class-block">
        <div class="class-block-head">
          <span class="det-badge ${badgeClass(cls)}">${esc(cls)}</span>
          <span class="pill ${normLabel(cls) === "pushup" ? "pill-emerald" : "pill-cyan"}">F1 ${pct(m.f1)}</span>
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

  if (item.confusion_matrix && item.confusion_labels) {
    const labels = item.confusion_labels;
    const mat = item.confusion_matrix;
    const maxVal = Math.max(1, ...mat.flat());
    const header = `<tr><th>Pred \\ Aktual</th>${labels.map((l) => `<th>${esc(l)}</th>`).join("")}</tr>`;
    const body = mat.map((row, i) => `
      <tr>
        <th>${esc(labels[i])}</th>
        ${row.map((val, j) => {
          const alpha = (0.12 + (val / maxVal) * 0.68).toFixed(2);
          const bg = i === j ? `rgba(16, 185, 129, ${alpha})` : val > 0 ? `rgba(244, 63, 94, ${Math.min(0.65, alpha)})` : `rgba(15, 23, 42, 0.5)`;
          return `<td class="cm-cell" style="background:${bg}">${Math.round(val)}</td>`;
        }).join("")}
      </tr>
    `).join("");
    $("#cmWrap").innerHTML = `<table class="cm-table"><thead>${header}</thead><tbody>${body}</tbody></table>`;
  }

  const plots = STATE.overview?.eval_plots?.[item.scenario] || [];
  $("#plotGallery").innerHTML = plots.map((p) => `
    <div class="plot-card" data-src="/eval-assets/${esc(p.file)}" data-label="${esc(p.label)}">
      <img src="/eval-assets/${esc(p.file)}" alt="${esc(p.label)}" loading="lazy" />
      <span>${esc(p.label)}</span>
    </div>
  `).join("") || `<p class="muted">Belum ada gambar kurva evaluasi.</p>`;

  $$("#plotGallery .plot-card").forEach((card) => {
    card.addEventListener("click", () => openLightbox(card.dataset.src, card.dataset.label));
  });

  renderClassCompareTable(item);
}

// ------------------------------------------------------------------ Scenario Bar Chart (Akurasi vs FPS)
function bindBarChips() {
  $$("#barAccChips .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("#barAccChips .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      STATE.barAccMetric = btn.dataset.acc;
      renderScenarioBarChart();
    });
  });

  $$("#barSpeedChips .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("#barSpeedChips .chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      STATE.barSpeedMetric = btn.dataset.speed;
      renderScenarioBarChart();
    });
  });
}

function renderScenarioBarChart() {
  const evals = STATE.overview?.eval_summary || [];
  const container = $("#scenarioBarChart");
  const legendEl = $("#barLegend");
  const noteEl = $("#barNote");

  if (!evals.length) {
    container.innerHTML = `<p class="muted">Belum ada data evaluasi di <code>results/eval/summary.json</code>.</p>`;
    legendEl.innerHTML = "";
    noteEl.classList.add("hidden");
    return;
  }

  if (evals.length === 1) {
    noteEl.textContent = "Saat ini baru 1 skenario terevaluasi (" + evals[0].scenario + "). Grafik akan otomatis bertambah setiap kali skenario pembanding selesai dievaluasi dengan scripts/evaluate.py.";
    noteEl.classList.remove("hidden");
  } else {
    noteEl.classList.add("hidden");
  }

  const accLabels = {
    map50: "mAP@0.5",
    map50_95: "mAP@0.5:0.95",
    f1: "F1-Score",
    precision: "Precision",
    recall: "Recall",
  };
  const speedLabels = { fps_gpu: "FPS GPU", fps_cpu: "FPS CPU" };
  const accKey = STATE.barAccMetric;
  const spdKey = STATE.barSpeedMetric;

  legendEl.innerHTML = `
    <span class="legend-item"><span class="legend-swatch" style="background:#10b981"></span>${accLabels[accKey]} (%) — sumbu kiri</span>
    <span class="legend-item"><span class="legend-swatch" style="background:#38bdf8"></span>${speedLabels[spdKey]} — sumbu kanan</span>
  `;

  const W = 760, H = 290;
  const pad = { top: 28, right: 54, bottom: 48, left: 54 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const maxFpsRaw = Math.max(0, ...evals.map((e) => Number(e[spdKey] || 0)));
  const maxFps = Math.max(30, Math.ceil((maxFpsRaw * 1.25) / 10) * 10);

  const syAcc = (v) => pad.top + plotH - (Math.min(1.05, Math.max(0, v)) / 1.05) * plotH;
  const syFps = (v) => pad.top + plotH - (Math.min(maxFps, Math.max(0, v)) / maxFps) * plotH;

  let grid = "";
  for (let i = 0; i <= 5; i++) {
    const frac = i / 5;
    const accV = frac * 1.0;
    const fpsV = frac * maxFps;
    const y = pad.top + plotH - frac * plotH;
    grid += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="rgba(148,163,184,0.12)" />`;
    grid += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#6ee7b7" font-size="10" font-family="JetBrains Mono, monospace">${Math.round(accV * 100)}%</text>`;
    grid += `<text x="${W - pad.right + 8}" y="${y + 4}" text-anchor="start" fill="#7dd3fc" font-size="10" font-family="JetBrains Mono, monospace">${Math.round(fpsV)}</text>`;
  }

  const groupW = plotW / evals.length;
  const barW = Math.min(54, Math.max(18, groupW * 0.28));

  let bars = "";
  evals.forEach((e, i) => {
    const cx = pad.left + groupW * i + groupW / 2;
    const accVal = Number(e[accKey] || 0);
    const fpsVal = Number(e[spdKey] || 0);
    const yA = syAcc(accVal);
    const hA = pad.top + plotH - yA;
    const yF = syFps(fpsVal);
    const hF = pad.top + plotH - yF;

    bars += `
      <g class="bar-group" data-idx="${i}" style="cursor:pointer">
        <rect x="${cx - groupW / 2}" y="${pad.top}" width="${groupW}" height="${plotH}" fill="transparent"/>
        <rect x="${cx - barW - 4}" y="${yA}" width="${barW}" height="${hA}" rx="6" fill="#10b981" opacity="0.92"/>
        <text x="${cx - barW / 2 - 4}" y="${Math.max(14, yA - 6)}" text-anchor="middle" fill="#6ee7b7" font-size="10.5" font-weight="700" font-family="JetBrains Mono, monospace">${(accVal * 100).toFixed(1)}%</text>
        <rect x="${cx + 4}" y="${yF}" width="${barW}" height="${hF}" rx="6" fill="#38bdf8" opacity="0.92"/>
        <text x="${cx + barW / 2 + 4}" y="${Math.max(14, yF - 6)}" text-anchor="middle" fill="#7dd3fc" font-size="10.5" font-weight="700" font-family="JetBrains Mono, monospace">${fpsVal > 0 ? fpsVal.toFixed(1) : "—"}</text>
        <text x="${cx}" y="${H - 18}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="700">${esc(e.scenario)}</text>
      </g>
    `;
  });

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">
      ${grid}
      <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${W - pad.right}" y2="${pad.top + plotH}" stroke="rgba(148,163,184,0.28)"/>
      ${bars}
    </svg>
  `;

  const tooltip = $("#chartTooltip");
  container.querySelectorAll(".bar-group").forEach((g) => {
    const e = evals[Number(g.dataset.idx)];
    g.addEventListener("mousemove", (ev) => {
      tooltip.innerHTML = `
        <div style="margin-bottom:4px;color:#fff"><strong>${esc(e.scenario)}</strong></div>
        <div style="color:#10b981">${accLabels[accKey]}: <strong>${pct(e[accKey])}</strong></div>
        <div style="color:#38bdf8">${speedLabels[spdKey]}: <strong>${e[spdKey] ? `${e[spdKey]} FPS` : "—"}</strong></div>
        <div style="color:#cbd5e1">Inferensi: <strong>${e.inference_ms} ms</strong></div>
      `;
      tooltip.style.left = `${Math.min(ev.clientX + 16, window.innerWidth - 220)}px`;
      tooltip.style.top = `${ev.clientY - 12}px`;
      tooltip.classList.remove("hidden");
    });
    g.addEventListener("mouseleave", () => tooltip.classList.add("hidden"));
  });
}

// ------------------------------------------------------------------ Comparison Tables
function renderClassCompareTable(item) {
  const tbody = $("#classCompareTable tbody");
  if (!tbody) return;
  const entries = Object.entries(item?.per_class || {});
  const push = entries.find(([k]) => normLabel(k) === "pushup")?.[1];
  const squat = entries.find(([k]) => normLabel(k) === "squat")?.[1];

  if (!push || !squat) {
    tbody.innerHTML = `<tr><td colspan="4" class="muted">Data perbandingan kelas belum lengkap.</td></tr>`;
    return;
  }

  const getF1 = (m) => (m.f1 != null
    ? m.f1
    : (m.precision + m.recall > 0 ? (2 * m.precision * m.recall) / (m.precision + m.recall) : 0));

  const rows = [
    ["Precision", push.precision, squat.precision],
    ["Recall", push.recall, squat.recall],
    ["F1-Score", getF1(push), getF1(squat)],
    ["mAP@0.5", push.map50, squat.map50],
    ["mAP@0.5:0.95", push.map50_95, squat.map50_95],
  ];

  tbody.innerHTML = rows.map(([label, vPush, vSquat]) => {
    const diff = (Number(vSquat || 0) - Number(vPush || 0)) * 100;
    const abs = Math.abs(diff).toFixed(1);
    const badge = Math.abs(diff) < 0.05
      ? `<span class="pill pill-subtle">Seimbang</span>`
      : diff > 0
        ? `<span class="pill pill-cyan">Squat +${abs}%</span>`
        : `<span class="pill pill-emerald">Push-Up +${abs}%</span>`;
    return `
      <tr>
        <td>${esc(label)}</td>
        <td>${pct(vPush)}</td>
        <td>${pct(vSquat)}</td>
        <td>${badge}</td>
      </tr>
    `;
  }).join("");
}

function renderComparisonTable(evals) {
  const tbody = $("#comparisonTable tbody");
  if (!tbody) return;
  const trainSet = new Set(STATE.overview?.train_scenarios || []);
  const noteMap = Object.fromEntries(PLANNED_SCENARIOS.map((p) => [p.scenario, p.note]));
  const evalMap = new Set(evals.map((e) => e.scenario));

  const bestAcc = evals.length > 1 ? Math.max(...evals.map((e) => Number(e.map50_95 || 0))) : null;
  const bestFps = evals.length > 1 ? Math.max(...evals.map((e) => Number(e.fps_gpu || 0))) : null;

  const doneRows = evals.map((e) => {
    const isBestAcc = bestAcc != null && Number(e.map50_95 || 0) === bestAcc;
    const isBestFps = bestFps != null && bestFps > 0 && Number(e.fps_gpu || 0) === bestFps;
    const note = noteMap[e.scenario] || "Eksperimen tambahan";
    return `
      <tr>
        <td>
          ${esc(e.scenario)}${isBestAcc ? ` <span class="pill pill-emerald" style="margin-left:6px;padding:2px 7px;font-size:0.68rem;">Best</span>` : ""}
          <small class="sc-note">${esc(note)}</small>
        </td>
        <td><span class="pill pill-emerald">Selesai</span></td>
        <td>${pct(e.precision)}</td>
        <td>${pct(e.recall)}</td>
        <td>${pct(e.f1)}</td>
        <td>${pct(e.map50)}</td>
        <td><strong>${pct(e.map50_95)}</strong></td>
        <td>${e.inference_ms} ms</td>
        <td>${e.fps_gpu ? (isBestFps ? `<strong style="color:#7dd3fc">${e.fps_gpu} FPS</strong>` : `${e.fps_gpu} FPS`) : "—"}</td>
        <td>${e.fps_cpu ? `${e.fps_cpu} FPS` : "—"}</td>
      </tr>
    `;
  });

  const pendingRows = PLANNED_SCENARIOS
    .filter((p) => !evalMap.has(p.scenario))
    .map((p) => {
      const statusBadge = trainSet.has(p.scenario)
        ? `<span class="pill pill-amber">Belum Dievaluasi</span>`
        : `<span class="pill pill-subtle">Belum Dilatih</span>`;
      return `
        <tr class="row-pending">
          <td>
            ${esc(p.scenario)}
            <small class="sc-note">${esc(p.note)}</small>
          </td>
          <td>${statusBadge}</td>
          <td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td>
        </tr>
      `;
    });

  tbody.innerHTML = [...doneRows, ...pendingRows].join("");
}

function bindAbCompare() {
  const a = $("#abSelectA");
  const b = $("#abSelectB");
  if (a) a.addEventListener("change", renderAbCompareTable);
  if (b) b.addEventListener("change", renderAbCompareTable);
}

async function renderAbCompareTable() {
  const aSel = $("#abSelectA");
  const bSel = $("#abSelectB");
  const tbody = $("#abCompareTable tbody");
  const notice = $("#abNotice");
  const headA = $("#abHeadA");
  const headB = $("#abHeadB");
  if (!aSel || !bSel || !tbody) return;

  const scA = aSel.value;
  const scB = bSel.value;
  if (headA) headA.textContent = scA || "Skenario A";
  if (headB) headB.textContent = scB || "Skenario B";

  if (!scA) {
    tbody.innerHTML = `<tr><td colspan="4" class="muted">Belum ada data skenario untuk dibandingkan.</td></tr>`;
    if (notice) notice.classList.add("hidden");
    return;
  }

  const evals = STATE.overview?.eval_summary || [];
  const evalA = evals.find((e) => e.scenario === scA) || null;
  const evalB = scB ? (evals.find((e) => e.scenario === scB) || null) : null;
  const [trA, trB] = await Promise.all([
    fetchTrainingData(scA),
    scB ? fetchTrainingData(scB) : Promise.resolve(null),
  ]);

  if (notice) {
    if (!scB) {
      notice.textContent = "Pilih Skenario B setelah skenario pembanding selesai dilatih/dievaluasi agar kolom selisih terisi otomatis.";
      notice.classList.remove("hidden");
    } else if (scA === scB) {
      notice.textContent = "Skenario A dan B sama — selisih bernilai 0.";
      notice.classList.remove("hidden");
    } else {
      notice.classList.add("hidden");
    }
  }

  const fmtDiff = (vA, vB, { unit = "", decimals = 1, scale = 1, higherIsBetter = true, eps = 0.05 } = {}) => {
    if (vA == null || vB == null) return `<span class="muted">—</span>`;
    const d = (Number(vB) - Number(vA)) * scale;
    if (Math.abs(d) < eps) return `<span class="muted">0${unit}</span>`;
    const sign = d > 0 ? "+" : "";
    const good = higherIsBetter ? d > 0 : d < 0;
    return `<span class="${good ? "diff-pos" : "diff-neg"}">${sign}${d.toFixed(decimals)}${unit}</span>`;
  };

  const fitBadge = (tr) => {
    const st = tr?.analysis?.status;
    if (!st) return "—";
    const cls = st === "good_fit" ? "pill-emerald" : st === "overfitting" ? "pill-amber" : "pill-subtle";
    return `<span class="pill ${cls}">${esc(st.replace("_", " ").toUpperCase())}</span>`;
  };

  const rows = [
    ["Precision", pct(evalA?.precision), pct(evalB?.precision), fmtDiff(evalA?.precision, evalB?.precision, { scale: 100, unit: "%", decimals: 1, eps: 0.05 })],
    ["Recall", pct(evalA?.recall), pct(evalB?.recall), fmtDiff(evalA?.recall, evalB?.recall, { scale: 100, unit: "%", decimals: 1, eps: 0.05 })],
    ["F1-Score", pct(evalA?.f1), pct(evalB?.f1), fmtDiff(evalA?.f1, evalB?.f1, { scale: 100, unit: "%", decimals: 1, eps: 0.05 })],
    ["mAP@0.5", pct(evalA?.map50), pct(evalB?.map50), fmtDiff(evalA?.map50, evalB?.map50, { scale: 100, unit: "%", decimals: 1, eps: 0.05 })],
    ["mAP@0.5:0.95", pct(evalA?.map50_95), pct(evalB?.map50_95), fmtDiff(evalA?.map50_95, evalB?.map50_95, { scale: 100, unit: "%", decimals: 1, eps: 0.05 })],
    ["Inferensi", evalA?.inference_ms != null ? `${evalA.inference_ms} ms` : "—", evalB?.inference_ms != null ? `${evalB.inference_ms} ms` : "—", fmtDiff(evalA?.inference_ms, evalB?.inference_ms, { unit: " ms", decimals: 2, higherIsBetter: false, eps: 0.05 })],
    ["FPS GPU", evalA?.fps_gpu ? `${evalA.fps_gpu} FPS` : "—", evalB?.fps_gpu ? `${evalB.fps_gpu} FPS` : "—", fmtDiff(evalA?.fps_gpu || null, evalB?.fps_gpu || null, { unit: " FPS", decimals: 2, eps: 0.05 })],
    ["FPS CPU", evalA?.fps_cpu ? `${evalA.fps_cpu} FPS` : "—", evalB?.fps_cpu ? `${evalB.fps_cpu} FPS` : "—", fmtDiff(evalA?.fps_cpu || null, evalB?.fps_cpu || null, { unit: " FPS", decimals: 2, eps: 0.05 })],
    ["Best Epoch", trA?.analysis ? `#${trA.analysis.best_epoch} / ${trA.analysis.total_epochs}` : "—", trB?.analysis ? `#${trB.analysis.best_epoch} / ${trB.analysis.total_epochs}` : "—", `<span class="muted">—</span>`],
    ["Train Loss Akhir", trA?.analysis ? trA.analysis.final_train_loss.toFixed(3) : "—", trB?.analysis ? trB.analysis.final_train_loss.toFixed(3) : "—", fmtDiff(trA?.analysis?.final_train_loss, trB?.analysis?.final_train_loss, { decimals: 3, higherIsBetter: false, eps: 0.001 })],
    ["Val Loss Akhir", trA?.analysis ? trA.analysis.final_val_loss.toFixed(3) : "—", trB?.analysis ? trB.analysis.final_val_loss.toFixed(3) : "—", fmtDiff(trA?.analysis?.final_val_loss, trB?.analysis?.final_val_loss, { decimals: 3, higherIsBetter: false, eps: 0.001 })],
    ["Status Fit", fitBadge(trA), fitBadge(trB), `<span class="muted">—</span>`],
  ];

  tbody.innerHTML = rows.map(([m, vA, vB, d]) => `
    <tr>
      <td>${esc(m)}</td>
      <td>${vA}</td>
      <td>${vB}</td>
      <td>${d}</td>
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
    <div class="ds-card"><span>Total Gambar</span><strong>${totalImages}</strong><small>${esc(sources || "Dataset final")}</small></div>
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

function renderDetList(container, dets) {
  if (!dets || !dets.length) {
    container.innerHTML = `<div class="det-item"><span class="muted">Tidak ada gerakan terdeteksi (coba turunkan confidence).</span></div>`;
    return;
  }
  container.innerHTML = dets.map((d) => `
    <div class="det-item">
      <span class="det-badge ${badgeClass(d.label)}">${esc(d.label)}</span>
      <span class="det-conf">${(d.confidence * 100).toFixed(1)}%</span>
    </div>
  `).join("");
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
    renderDetList($("#imgDetList"), data.detections);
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

// ------------------------------------------------------------------ Webcam Real-Time (Anti-Kedip Tracker)
function computeIoU(a, b) {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  return inter / Math.max(areaA + areaB - inter, 1e-6);
}

function bindWebcam() {
  $("#btnStartCam").addEventListener("click", startWebcam);
  $("#btnStopCam").addEventListener("click", stopWebcam);
  $("#chkMirrorCam").addEventListener("change", () => {
    $("#camVideo").classList.toggle("mirrored", $("#chkMirrorCam").checked);
  });
}

async function startWebcam() {
  if (STATE.camRunning) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 540 } },
      audio: false,
    });
    STATE.camStream = stream;
    STATE.camRunning = true;
    const runId = ++STATE.camRunId;

    const video = $("#camVideo");
    video.srcObject = stream;
    video.classList.toggle("mirrored", $("#chkMirrorCam").checked);
    await video.play();

    $("#camPlaceholder").classList.add("hidden");
    $("#btnStartCam").classList.add("hidden");
    $("#btnStopCam").classList.remove("hidden");
    $("#camStatus").textContent = "LIVE · Mendeteksi";
    $("#camStatus").className = "pill pill-emerald";
    $("#camFps").classList.remove("hidden");
    $("#camTrackMode").classList.remove("hidden");

    runWebcamLoop(runId);
  } catch (err) {
    alert("Tidak dapat mengakses kamera: " + err.message);
  }
}

function stopWebcam() {
  STATE.camRunning = false;
  STATE.camRunId++;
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
  $("#camTrackMode").classList.add("hidden");
  $("#camLiveLabel").textContent = "Menunggu deteksi...";
}

async function runWebcamLoop(runId) {
  const video = $("#camVideo");
  const canvas = $("#camCanvas");
  const ctx = canvas.getContext("2d");
  const capture = document.createElement("canvas");
  const capCtx = capture.getContext("2d");

  let tracks = [];
  let lastModel = $("#modelSelect").value;
  const HOLD_MS = 750;      // tahan kotak maksimal 0,75 detik saat transisi/blur
  const EMA_ALPHA = 0.50;   // smoothing koordinat bbox agar tidak bergetar
  const MATCH_IOU = 0.25;

  while (STATE.camRunning && STATE.camRunId === runId) {
    if (video.readyState < 2 || !video.videoWidth) {
      await new Promise((r) => setTimeout(r, 80));
      continue;
    }

    const t0 = performance.now();
    capture.width = 640;
    capture.height = Math.round((video.videoHeight / video.videoWidth) * 640);
    capCtx.drawImage(video, 0, 0, capture.width, capture.height);

    const blob = await new Promise((resolve) => capture.toBlob(resolve, "image/jpeg", 0.82));
    if (!blob || !STATE.camRunning || STATE.camRunId !== runId) break;

    const conf = parseFloat($("#confSlider").value);
    const antiFlicker = $("#chkAntiFlicker").checked;
    const lowConf = antiFlicker ? Math.max(0.15, Math.min(conf, +(conf - 0.25).toFixed(2))) : conf;
    const modelName = $("#modelSelect").value;
    if (modelName !== lastModel) {
      tracks = [];
      lastModel = modelName;
    }

    try {
      const url = `/api/predict/frame?conf=${conf}&low_conf=${lowConf}&model=${encodeURIComponent(modelName)}`;
      const res = await fetch(url, { method: "POST", body: blob });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (!STATE.camRunning || STATE.camRunId !== runId) break;

      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const now = performance.now();
      const rawDets = (data.detections || []).map((d) => ({
        label: d.label,
        canonical: d.canonical || normLabel(d.label),
        confidence: d.confidence,
        bbox: d.bbox_norm,
      }));

      let renderItems = [];
      let heldCount = 0;

      if (antiFlicker) {
        rawDets.sort((a, b) => b.confidence - a.confidence);
        const matchedTrackIdx = new Set();

        for (const det of rawDets) {
          let bestIdx = -1;
          let bestIoU = MATCH_IOU;
          for (let i = 0; i < tracks.length; i++) {
            if (matchedTrackIdx.has(i)) continue;
            if (tracks[i].canonical !== det.canonical) continue;
            const iou = computeIoU(tracks[i].bbox, det.bbox);
            if (iou >= bestIoU) {
              bestIoU = iou;
              bestIdx = i;
            }
          }

          if (bestIdx !== -1 && det.confidence >= lowConf) {
            const tr = tracks[bestIdx];
            tr.bbox = tr.bbox.map((v, k) => v * (1 - EMA_ALPHA) + det.bbox[k] * EMA_ALPHA);
            tr.confidence = tr.confidence * 0.4 + det.confidence * 0.6;
            tr.label = det.label;
            tr.lastSeen = now;
            tr.isHeld = false;
            matchedTrackIdx.add(bestIdx);
          } else if (det.confidence >= conf) {
            tracks.push({
              label: det.label,
              canonical: det.canonical,
              confidence: det.confidence,
              bbox: [...det.bbox],
              lastSeen: now,
              isHeld: false,
            });
            matchedTrackIdx.add(tracks.length - 1);
          }
        }

        const nextTracks = [];
        for (let i = 0; i < tracks.length; i++) {
          const tr = tracks[i];
          const age = now - tr.lastSeen;
          if (matchedTrackIdx.has(i)) {
            tr.alpha = 1.0;
            nextTracks.push(tr);
          } else if (age <= HOLD_MS) {
            tr.isHeld = true;
            tr.alpha = Math.max(0.28, 0.85 * (1 - age / HOLD_MS));
            heldCount++;
            nextTracks.push(tr);
          }
        }
        tracks = nextTracks;
        renderItems = tracks;
      } else {
        tracks = [];
        renderItems = rawDets
          .filter((d) => d.confidence >= conf)
          .map((d) => ({ ...d, alpha: 1.0, isHeld: false }));
      }

      const mirrored = $("#chkMirrorCam").checked;
      renderItems.forEach((d) => {
        const [nx1, ny1, nx2, ny2] = d.bbox;
        const x = (mirrored ? 1 - nx2 : nx1) * canvas.width;
        const y = ny1 * canvas.height;
        const w = (nx2 - nx1) * canvas.width;
        const h = (ny2 - ny1) * canvas.height;
        const color = labelColor(d.label);

        ctx.globalAlpha = d.alpha ?? 1.0;
        ctx.strokeStyle = color;
        ctx.lineWidth = 4;
        ctx.strokeRect(x, y, w, h);

        const suffix = d.isHeld ? " ·" : "";
        const text = `${d.label.toUpperCase()} ${(d.confidence * 100).toFixed(0)}%${suffix}`;
        ctx.font = "700 18px 'JetBrains Mono', monospace";
        const tw = ctx.measureText(text).width + 18;
        const tx = Math.max(0, Math.min(x, canvas.width - tw));
        const ty = Math.max(0, y - 30);
        ctx.fillStyle = color;
        ctx.fillRect(tx, ty, tw, 28);
        ctx.fillStyle = "#070b14";
        ctx.fillText(text, tx + 9, ty + 20);
      });
      ctx.globalAlpha = 1.0;

      const fps = 1000 / Math.max(performance.now() - t0, 1);
      $("#camStatus").textContent = "LIVE · Mendeteksi";
      $("#camStatus").className = "pill pill-emerald";
      $("#camFps").textContent = `${fps.toFixed(1)} FPS · ${data.inference_ms} ms`;

      const modeEl = $("#camTrackMode");
      if (!antiFlicker) {
        modeEl.textContent = "Raw";
        modeEl.className = "pill pill-subtle";
      } else if (heldCount > 0) {
        modeEl.textContent = "Hold Stabil";
        modeEl.className = "pill pill-cyan";
      } else {
        modeEl.textContent = "Anti-Kedip";
        modeEl.className = "pill pill-emerald";
      }

      $("#camLiveLabel").textContent = renderItems.length
        ? `Terdeteksi: ${renderItems.map((d) => `${d.label.toUpperCase()} (${(d.confidence * 100).toFixed(0)}%)`).join(", ")}`
        : "Tidak ada gerakan terdeteksi";
    } catch {
      if (!STATE.camRunning || STATE.camRunId !== runId) break;
      $("#camStatus").textContent = "Koneksi ulang...";
      $("#camStatus").className = "pill pill-subtle";
      await new Promise((r) => setTimeout(r, 250));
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
