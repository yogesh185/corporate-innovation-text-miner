let currentMode = "production";
let pollTimer = null;
let elapsedTimer = null;
let startTimeMs = 0;
let selectedFiles = [];
let chartInstances = [];
let lastResultPayload = null;

const RING_CIRCUMFERENCE = 2 * Math.PI * 52; // 326.73

// ---- Theme Management (Light / Dark) ----
function initTheme() {
  const saved = localStorage.getItem("citm_theme") || "dark";
  document.documentElement.classList.toggle("dark", saved === "dark");
}
initTheme();

function toggleTheme() {
  const isDark = document.documentElement.classList.toggle("dark");
  localStorage.setItem("citm_theme", isDark ? "dark" : "light");
  showToast(`Switched to ${isDark ? "Dark" : "Light"} Mode`);
  if (lastResultPayload && !document.getElementById("pageDashboard").classList.contains("hidden")) {
    renderCharts(lastResultPayload);
  }
}

function isDarkMode() {
  return document.documentElement.classList.contains("dark");
}

// ---- Smooth Toast Notifications ----
function showToast(msg, type = "info") {
  const container = document.getElementById("toastContainer");
  const colors =
    type === "error"
      ? "bg-rose-600 text-white"
      : "bg-slate-900 dark:bg-slate-800 text-white border border-slate-700";
  const el = document.createElement("div");
  el.className = `px-4 py-2.5 rounded-xl text-xs font-medium shadow-lg animate-in ${colors}`;
  el.textContent = msg;
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 0.25s ease";
    setTimeout(() => el.remove(), 260);
  }, 2600);
}

window.addEventListener("resize", () => {
  chartInstances.forEach((c) => {
    try { c.resize(); } catch (_) {}
  });
});

function createChart(domId) {
  const el = document.getElementById(domId);
  const existing = echarts.getInstanceByDom(el);
  if (existing) existing.dispose();
  const inst = echarts.init(el, isDarkMode() ? "dark" : null);
  chartInstances.push(inst);
  return inst;
}

const dropZone = document.getElementById("dropZone");
const pdfFilesInput = document.getElementById("pdfFilesInput");

dropZone.addEventListener("click", () => pdfFilesInput.click());
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drop-active");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drop-active"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drop-active");
  if (e.dataTransfer.files.length) {
    selectedFiles = selectedFiles.concat(Array.from(e.dataTransfer.files));
    renderSelectedFiles(true);
  }
});
pdfFilesInput.addEventListener("change", () => {
  if (pdfFilesInput.files.length) {
    selectedFiles = selectedFiles.concat(Array.from(pdfFilesInput.files));
    renderSelectedFiles(true);
  }
});

function removeSelectedFile(idx) {
  selectedFiles.splice(idx, 1);
  renderSelectedFiles(false);
}

function renderSelectedFiles(notify = false) {
  const container = document.getElementById("selectedFilesList");
  if (!selectedFiles.length) {
    container.classList.add("hidden");
    container.innerHTML = "";
    return;
  }
  container.classList.remove("hidden");
  container.innerHTML = selectedFiles
    .map(
      (f, i) => `
      <div class="flex items-center justify-between bg-slate-100 dark:bg-slate-900/90 border border-slate-200 dark:border-slate-800 rounded-xl px-3 py-1.5 text-xs">
        <span class="truncate text-slate-800 dark:text-slate-200">${f.name} <span class="text-slate-500">(${(f.size / (1024 * 1024)).toFixed(2)} MB)</span></span>
        <button onclick="removeSelectedFile(${i})" class="ml-3 text-slate-400 hover:text-rose-500 font-bold">&times;</button>
      </div>`
    )
    .join("");
  if (notify) {
    showToast(`Added ${selectedFiles.length} file(s) ready for upload`);
    container.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function navigateTo(pageId) {
  document.querySelectorAll(".page-view").forEach((el) => el.classList.add("hidden"));
  document.getElementById(pageId).classList.remove("hidden");

  const map = { pageUpload: "navUpload", pageDashboard: "navDashboard", pageGuide: "navGuide" };
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.className = "nav-btn px-3 sm:px-4 py-1.5 rounded-lg text-xs font-semibold transition-all text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white";
  });
  document.getElementById(map[pageId]).className =
    "nav-btn px-3 sm:px-4 py-1.5 rounded-lg text-xs font-semibold transition-all bg-indigo-600 text-white shadow";

  window.scrollTo({ top: 0, behavior: "smooth" });
  setTimeout(() => {
    if (pageId === "pageDashboard" && lastResultPayload) {
      renderCharts(lastResultPayload);
    }
    window.dispatchEvent(new Event("resize"));
  }, 80);
}

function setMode(mode) {
  currentMode = mode;
  const btnProd = document.getElementById("btnModeProd");
  const btnDemo = document.getElementById("btnModeDemo");
  const demoBanner = document.getElementById("demoBanner");
  const prodCard = document.getElementById("prodInputsCard");

  if (mode === "demo") {
    btnDemo.className = "px-4 py-1.5 rounded-lg text-xs font-semibold transition-all bg-amber-500 text-slate-950 shadow";
    btnProd.className = "px-4 py-1.5 rounded-lg text-xs font-semibold transition-all text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white";
    demoBanner.classList.remove("hidden");
    prodCard.classList.add("opacity-45", "pointer-events-none");
    document.getElementById("chkSupervised").checked = true;
    document.getElementById("sldaKInput").value = 10;
    demoBanner.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } else {
    btnProd.className = "px-4 py-1.5 rounded-lg text-xs font-semibold transition-all bg-indigo-600 text-white shadow";
    btnDemo.className = "px-4 py-1.5 rounded-lg text-xs font-semibold transition-all text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white";
    demoBanner.classList.add("hidden");
    prodCard.classList.remove("opacity-45", "pointer-events-none");
  }
}

async function scanFolder() {
  const folder = document.getElementById("pdfDirInput").value.trim();
  const scanRes = document.getElementById("scanResult");
  if (!folder) return;
  const fd = new FormData();
  fd.append("folder_path", folder);
  try {
    const resp = await fetch("/api/scan-folder", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Scan failed");
    scanRes.textContent = `Found ${data.total_pdfs.toLocaleString()} PDF(s) across ~${data.companies_sampled} companies (sampled).`;
    scanRes.classList.remove("hidden");
    scanRes.scrollIntoView({ behavior: "smooth", block: "nearest" });
    showToast(`Scanned ${data.total_pdfs.toLocaleString()} PDFs`);
  } catch (err) {
    scanRes.textContent = `Scan error: ${err.message}`;
    scanRes.classList.remove("hidden");
    showToast(err.message, "error");
  }
}

function showLoadingModal() {
  document.getElementById("loadingModal").classList.remove("hidden");
  startTimeMs = Date.now();
  updateModalProgress(2, "Submitting job...");
  if (elapsedTimer) clearInterval(elapsedTimer);
  elapsedTimer = setInterval(() => {
    const sec = Math.floor((Date.now() - startTimeMs) / 1000);
    const mm = String(Math.floor(sec / 60)).padStart(2, "0");
    const ss = String(sec % 60).padStart(2, "0");
    document.getElementById("modalElapsed").textContent = `${mm}:${ss}`;
  }, 500);
}

function hideLoadingModal() {
  document.getElementById("loadingModal").classList.add("hidden");
  if (elapsedTimer) clearInterval(elapsedTimer);
}

function updateModalProgress(pct, msg) {
  const clamped = Math.max(0, Math.min(100, pct));
  const offset = RING_CIRCUMFERENCE * (1 - clamped / 100);
  document.getElementById("modalProgressRing").style.strokeDashoffset = offset;
  document.getElementById("modalPct").textContent = `${Math.round(clamped)}%`;
  document.getElementById("modalStageMsg").textContent = msg;

  const setStage = (id, state) => {
    const el = document.getElementById(id);
    const dot = el.querySelector("span");
    if (state === "done") {
      el.className = "flex items-center gap-2.5 text-emerald-600 dark:text-emerald-400 font-medium";
      dot.className = "w-2 h-2 rounded-full bg-emerald-500 dark:bg-emerald-400";
    } else if (state === "active") {
      el.className = "flex items-center gap-2.5 text-indigo-600 dark:text-cyan-300 font-semibold";
      dot.className = "w-2 h-2 rounded-full bg-indigo-500 dark:bg-cyan-400 animate-ping";
    } else {
      el.className = "flex items-center gap-2.5 text-slate-400 dark:text-slate-500";
      dot.className = "w-2 h-2 rounded-full bg-slate-300 dark:bg-slate-600";
    }
  };

  setStage("stExtract", clamped >= 35 ? "done" : clamped >= 5 ? "active" : "pending");
  setStage("stPrep", clamped >= 45 ? "done" : clamped >= 35 ? "active" : "pending");
  setStage("stLda", clamped >= 85 ? "done" : clamped >= 45 ? "active" : "pending");
  setStage("stSlda", clamped >= 95 ? "done" : clamped >= 85 ? "active" : "pending");
  setStage("stExport", clamped >= 100 ? "done" : clamped >= 95 ? "active" : "pending");
}

async function runPipeline() {
  const errorBox = document.getElementById("errorBox");
  errorBox.classList.add("hidden");
  showLoadingModal();

  const fd = new FormData();
  fd.append("mode", currentMode);
  fd.append("pdf_dir", document.getElementById("pdfDirInput").value.trim());
  fd.append("k_list", document.getElementById("kListInput").value.trim());
  fd.append("primary_k", document.getElementById("primaryKInput").value);
  fd.append("run_unsupervised", document.getElementById("chkUnsupervised").checked);
  fd.append("run_supervised", document.getElementById("chkSupervised").checked);
  fd.append("slda_k", document.getElementById("sldaKInput").value);
  fd.append("enable_ocr", document.getElementById("chkOcr").checked);
  fd.append("workers", document.getElementById("workersInput").value);

  if (currentMode === "production") {
    selectedFiles.forEach((f) => fd.append("pdf_files", f));
    const refFile = document.getElementById("refFileInput").files[0];
    if (refFile) fd.append("reference_file", refFile);
    const finFile = document.getElementById("finFileInput").files[0];
    if (finFile) fd.append("financial_file", finFile);
  }

  try {
    const resp = await fetch("/api/run", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Failed to start pipeline");
    pollStatus(data.job_id);
  } catch (err) {
    hideLoadingModal();
    errorBox.textContent = err.message;
    errorBox.classList.remove("hidden");
    errorBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function pollStatus(jobId) {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    try {
      const resp = await fetch(`/api/status/${jobId}`);
      const data = await resp.json();
      updateModalProgress(data.progress || 0, data.message || "Running...");
      if (data.status === "completed") {
        clearInterval(pollTimer);
        updateModalProgress(100, "Analysis Complete!");
        setTimeout(() => {
          hideLoadingModal();
          lastResultPayload = data.result;
          navigateTo("pageDashboard");
          renderResults(jobId, data.result);
          showToast("Analysis complete — exports ready!");
        }, 400);
      } else if (data.status === "error") {
        clearInterval(pollTimer);
        hideLoadingModal();
        const errBox = document.getElementById("errorBox");
        errBox.textContent = data.error || "Pipeline failed";
        errBox.classList.remove("hidden");
        errBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    } catch (err) {
      clearInterval(pollTimer);
      hideLoadingModal();
      const errBox = document.getElementById("errorBox");
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    }
  }, 600);
}

function renderResults(jobId, res) {
  document.getElementById("dashboardEmpty").classList.add("hidden");
  document.getElementById("resultsSection").classList.remove("hidden");

  const s = res.summary;
  document.getElementById("kpiDocs").textContent = s.documents.toLocaleString();
  document.getElementById("kpiCompanies").textContent = s.companies.toLocaleString();
  document.getElementById("kpiVocab").textContent = s.vocab_size.toLocaleString();
  document.getElementById("kpiK").textContent = `K=${s.primary_k}` + (s.best_topic_id !== null ? ` (T${s.best_topic_id})` : "");
  document.getElementById("kpiMae").textContent = s.slda_mae !== null && s.slda_mae !== undefined ? s.slda_mae : "N/A";

  document.getElementById("dlPanelCsv").href = `/api/download/${jobId}/panel_csv`;
  document.getElementById("dlPanelXlsx").href = `/api/download/${jobId}/panel_xlsx`;
  document.getElementById("dlDocDistCsv").href = `/api/download/${jobId}/doc_dist_csv`;
  document.getElementById("dlTopicWordCsv").href = `/api/download/${jobId}/topic_word_csv`;
  document.getElementById("dlBundleZip").href = `/api/download/${jobId}/bundle_zip`;

  renderTable("panelTable", res.panel_columns, res.panel);
  if (res.doc_topic_dist && res.doc_topic_dist.length) {
    renderTable("distTable", Object.keys(res.doc_topic_dist[0]), res.doc_topic_dist);
  }
  if (res.topics && res.topics.length) {
    renderTable("topicsTable", Object.keys(res.topics[0]), res.topics);
  }

  renderCharts(res);
}

function renderTable(tableId, columns, rows) {
  const tbl = document.getElementById(tableId);
  if (!rows || !rows.length) {
    tbl.innerHTML = "<tr><td class='p-4 text-slate-500'>No rows</td></tr>";
    return;
  }
  const thead = `<thead class="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400 uppercase text-[11px]"><tr>${columns
    .map((c) => `<th class="py-2.5 px-3 font-semibold whitespace-nowrap">${c}</th>`)
    .join("")}</tr></thead>`;
  const tbody = `<tbody class="divide-y divide-slate-200/70 dark:divide-slate-800/60">${rows
    .map(
      (r) =>
        `<tr class="hover:bg-slate-100 dark:hover:bg-slate-800/40 transition">${columns
          .map((c) => `<td class="py-2 px-3 whitespace-nowrap">${r[c] ?? ""}</td>`)
          .join("")}</tr>`
    )
    .join("")}</tbody>`;
  tbl.innerHTML = thead + tbody;
}

function renderCharts(res) {
  chartInstances = [];
  const dark = isDarkMode();
  const axisLabelColor = dark ? "#94a3b8" : "#475569";
  const hmColors = dark ? ["#0f172a", "#4f46e5", "#22d3ee"] : ["#f1f5f9", "#6366f1", "#0891b2"];

  const trajChart = createChart("chartTrajectory");
  const byComp = {};
  const yearsSet = new Set();
  res.panel.forEach((r) => {
    if (r.Year != null && r.Text_Innovation_Score != null) {
      yearsSet.add(r.Year);
      byComp[r.Company_Name] = byComp[r.Company_Name] || {};
      byComp[r.Company_Name][r.Year] = r.Text_Innovation_Score;
    }
  });
  const years = Array.from(yearsSet).sort((a, b) => a - b);
  const series = Object.keys(byComp).slice(0, 10).map((comp) => ({
    name: comp,
    type: "line",
    smooth: true,
    symbolSize: 8,
    data: years.map((y) => byComp[comp][y] ?? null),
  }));
  trajChart.setOption({
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    legend: { bottom: 0, textStyle: { color: axisLabelColor, fontSize: 11 } },
    grid: { top: 40, left: 55, right: 24, bottom: 48 },
    xAxis: { type: "category", data: years, axisLabel: { color: axisLabelColor } },
    yAxis: { type: "value", name: "Z-Score", nameTextStyle: { color: axisLabelColor }, axisLabel: { color: axisLabelColor } },
    series,
  });

  const klChart = createChart("chartKlDist");
  const klLabels = res.panel.map((r) => `${r.Company_Name} (${r.Year ?? ""})`);
  const klVals = res.panel.map((r) => r.Raw_KL_Divergence);
  klChart.setOption({
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    grid: { top: 40, left: 60, right: 24, bottom: 82 },
    xAxis: { type: "category", data: klLabels, axisLabel: { rotate: 28, fontSize: 10, color: axisLabelColor } },
    yAxis: { type: "value", name: "Raw KL Div", nameTextStyle: { color: axisLabelColor }, axisLabel: { color: axisLabelColor } },
    series: [{ type: "bar", data: klVals, itemStyle: { color: "#06b6d4", borderRadius: [6, 6, 0, 0] } }],
  });

  if (res.doc_topic_dist && res.doc_topic_dist.length) {
    const hmChart = createChart("chartHeatmap");
    const rows = res.doc_topic_dist.slice(0, 20);
    const topicKeys = Object.keys(rows[0]).filter((k) => k.startsWith("Topic_")).slice(0, 25);
    const yLabels = rows.map((r) => (r.CIN === "REFERENCE" ? "REFERENCE TEXTBOOK" : `${r.Company_Name} (${r.Year ?? ""})`));
    const dataPts = [];
    rows.forEach((r, yi) => {
      topicKeys.forEach((tk, xi) => {
        dataPts.push([xi, yi, Number(r[tk] || 0).toFixed(3)]);
      });
    });
    hmChart.setOption({
      backgroundColor: "transparent",
      tooltip: { position: "top" },
      grid: { top: 15, left: 175, right: 25, bottom: 92 },
      xAxis: { type: "category", data: topicKeys, axisLabel: { rotate: 40, fontSize: 10, color: axisLabelColor } },
      yAxis: { type: "category", data: yLabels, axisLabel: { fontSize: 10, color: axisLabelColor } },
      visualMap: { min: 0, max: 0.35, calculable: true, orient: "horizontal", left: "center", bottom: 4, textStyle: { color: axisLabelColor }, inRange: { color: hmColors } },
      series: [{ type: "heatmap", data: dataPts }],
    });
  }

  const pfiCard = document.getElementById("pfiCard");
  const benchCard = document.getElementById("sldaBenchCard");
  if (res.slda && res.slda.pfi_top && res.slda.pfi_top.length) {
    pfiCard.classList.remove("hidden");
    benchCard.classList.remove("hidden");
    document.getElementById("sldaMetricsJson").textContent = JSON.stringify(res.slda.metrics, null, 2);
    const pfiChart = createChart("chartPfi");
    const topPfi = res.slda.pfi_top.slice(0, 10).reverse();
    pfiChart.setOption({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis" },
      grid: { top: 20, left: 75, right: 30, bottom: 48 },
      xAxis: { type: "value", name: "MAE Increase", nameLocation: "middle", nameGap: 28, nameTextStyle: { color: axisLabelColor }, axisLabel: { color: axisLabelColor } },
      yAxis: { type: "category", data: topPfi.map((r) => `Topic ${r.topic_id}`), axisLabel: { color: axisLabelColor } },
      series: [{ type: "bar", data: topPfi.map((r) => r.pfi_mae_increase), itemStyle: { color: "#6366f1", borderRadius: [0, 6, 6, 0] } }],
    });
  } else {
    pfiCard.classList.add("hidden");
    benchCard.classList.add("hidden");
  }

  const corrCard = document.getElementById("corrCard");
  if (res.corr && res.corr.columns && res.corr.columns.length > 1) {
    corrCard.classList.remove("hidden");
    const corrChart = createChart("chartCorr");
    const pts = [];
    res.corr.matrix.forEach((row, i) => row.forEach((v, j) => pts.push([j, i, v])));
    corrChart.setOption({
      backgroundColor: "transparent",
      tooltip: { position: "top" },
      grid: { top: 20, left: 175, right: 20, bottom: 55 },
      xAxis: { type: "category", data: res.corr.columns, axisLabel: { fontSize: 10, color: axisLabelColor } },
      yAxis: { type: "category", data: res.corr.columns, axisLabel: { fontSize: 10, color: axisLabelColor } },
      visualMap: { min: -1, max: 1, show: false, inRange: { color: ["#f43f5e", dark ? "#1e293b" : "#e2e8f0", "#10b981"] } },
      series: [{ type: "heatmap", data: pts, label: { show: true } }],
    });
  } else {
    corrCard.classList.add("hidden");
  }
}

function switchTab(tabId, btn) {
  document.querySelectorAll(".tab-pane").forEach((el) => el.classList.add("hidden"));
  document.getElementById(tabId).classList.remove("hidden");
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.className = "tab-btn px-4 py-2 rounded-xl text-xs font-semibold text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white";
  });
  btn.className = "tab-btn px-4 py-2 rounded-xl text-xs font-semibold bg-indigo-600/15 text-indigo-700 dark:text-indigo-300 border border-indigo-500/30";
  document.getElementById("dashboardSubNav").scrollIntoView({ behavior: "smooth", block: "nearest" });
  setTimeout(() => window.dispatchEvent(new Event("resize")), 60);
}
