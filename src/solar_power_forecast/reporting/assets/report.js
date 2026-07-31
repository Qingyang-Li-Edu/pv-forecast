(() => {
  "use strict";

  const DATA = window.TIANYANYUN_REPORT_DATA || {};
  const CURVE_INDEX = window.TIANYANYUN_CURVE_INDEX = window.TIANYANYUN_CURVE_INDEX || {};
  const CURVE_PARTS = window.TIANYANYUN_CURVE_PARTS = window.TIANYANYUN_CURVE_PARTS || {};
  const loadedScripts = new Map();

  const formatNumber = (value, digits = 2) => Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "N/A";
  const formatPercent = (value, digits = 2) => Number.isFinite(Number(value)) ? `${Number(value).toFixed(digits)}%` : "N/A";
  const displayTime = (value) => String(value || "").replace("T", " ").replace(/:00$/, "");
  const issueDate = (value) => String(value || "").slice(0, 10);
  const issueClock = (value) => String(value || "").slice(11, 16);

  function loadScript(source) {
    if (loadedScripts.has(source)) return loadedScripts.get(source);
    const promise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = source;
      script.async = true;
      script.onload = () => resolve();
      script.onerror = () => reject(new Error(`无法加载本地曲线分片：${source}`));
      document.head.appendChild(script);
    });
    loadedScripts.set(source, promise);
    promise.catch(() => loadedScripts.delete(source));
    return promise;
  }

  function activateTab(panelId, moveFocus = false) {
    document.querySelectorAll("[role=tab]").forEach((button) => {
      const selected = button.getAttribute("aria-controls") === panelId;
      button.setAttribute("aria-selected", String(selected));
      button.tabIndex = selected ? 0 : -1;
      if (selected && moveFocus) button.focus();
    });
    document.querySelectorAll("[role=tabpanel]").forEach((panel) => {
      panel.hidden = panel.id !== panelId;
    });
    syncCurveBrowsers(panelId);
    const nextHash = panelId.replace(/^tab-/, "");
    if (history.replaceState) history.replaceState(null, "", `#${nextHash}`);
  }

  function initTabs() {
    const tabs = Array.from(document.querySelectorAll("[role=tab]"));
    tabs.forEach((button, index) => {
      button.addEventListener("click", () => activateTab(button.getAttribute("aria-controls")));
      button.addEventListener("keydown", (event) => {
        if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
        event.preventDefault();
        let targetIndex = index;
        if (event.key === "ArrowLeft") targetIndex = (index - 1 + tabs.length) % tabs.length;
        if (event.key === "ArrowRight") targetIndex = (index + 1) % tabs.length;
        if (event.key === "Home") targetIndex = 0;
        if (event.key === "End") targetIndex = tabs.length - 1;
        activateTab(tabs[targetIndex].getAttribute("aria-controls"), true);
      });
    });
    document.querySelectorAll("[data-open-tab]").forEach((button) => {
      button.addEventListener("click", () => activateTab(`tab-${button.dataset.openTab}`));
    });
    const initial = location.hash.slice(1);
    const panel = document.getElementById(`tab-${initial}`);
    activateTab(panel?.id || "tab-overview");
  }

  function initLightbox() {
    const dialog = document.querySelector("#image-dialog");
    if (!dialog || typeof dialog.showModal !== "function") return;
    const image = dialog.querySelector("img");
    const close = dialog.querySelector(".dialog-close");
    document.querySelectorAll("[data-lightbox]").forEach((link) => {
      link.addEventListener("click", (event) => {
        event.preventDefault();
        image.src = link.href;
        image.alt = link.querySelector("img")?.alt || "报告图表";
        dialog.showModal();
      });
    });
    close?.addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (event) => {
      if (event.target === dialog) dialog.close();
    });
  }

  function initHorizonTables() {
    document.querySelectorAll("[data-horizon-section]").forEach((section) => {
      const table = section.querySelector("table");
      const filter = section.querySelector("[data-horizon-filter]");
      const body = table?.querySelector("tbody");
      if (!table || !filter || !body) return;
      const rows = Array.from(body.rows);
      filter.addEventListener("change", () => {
        rows.forEach((row) => {
          const status = row.dataset.sampleStatus;
          row.hidden = filter.value !== "all" && status !== filter.value;
        });
      });
      table.querySelectorAll("[data-sort-key]").forEach((button) => {
        button.addEventListener("click", () => {
          const key = button.dataset.sortKey;
          const ascending = button.dataset.sortDirection !== "asc";
          table.querySelectorAll("[data-sort-key]").forEach((other) => { other.dataset.sortDirection = ""; });
          button.dataset.sortDirection = ascending ? "asc" : "desc";
          rows.sort((left, right) => {
            const a = Number(left.dataset[key]);
            const b = Number(right.dataset[key]);
            if (!Number.isFinite(a) && !Number.isFinite(b)) return 0;
            if (!Number.isFinite(a)) return 1;
            if (!Number.isFinite(b)) return -1;
            return ascending ? a - b : b - a;
          }).forEach((row) => body.appendChild(row));
        });
      });
    });
  }

  function distinctDates(entries) {
    return [...new Set(entries.map((entry) => entry.issue_date))].sort();
  }

  function setOptions(select, values, selected, labeler) {
    select.innerHTML = "";
    values.forEach((value) => {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = labeler(value);
      option.selected = value === selected;
      select.appendChild(option);
    });
  }

  function normalizeCurveEntries(index) {
    const expected = Number(index?.expected_point_count);
    const expectedPointCount = Number.isFinite(expected) && expected > 0 ? expected : null;
    return (index?.entries || []).map((raw) => {
      if (!Array.isArray(raw)) return raw;
      const [issueTime, pointCount, complete, hasGenerationTime] = raw;
      const date = issueDate(issueTime);
      return {
        scale: index.scale,
        issue_time: String(issueTime),
        issue_date: date,
        part: `assets/curves/${index.scale}/${date}.js`,
        point_count: Number(pointCount),
        expected_point_count: expectedPointCount,
        is_complete: Boolean(complete),
        has_generation_time: Boolean(hasGenerationTime),
      };
    });
  }

  function localCurveMetric(points) {
    const generation = points.filter((point) => Boolean(point[6]));
    if (!generation.length || !Number(DATA.capacity_kw)) return { accuracy: null, rmse: null, count: generation.length };
    const mse = generation.reduce((total, point) => total + (point[2] - point[3]) ** 2, 0) / generation.length;
    const value = Math.sqrt(mse);
    return { accuracy: (1 - value / Number(DATA.capacity_kw)) * 100, rmse: value, count: generation.length };
  }

  function drawLine(context, points, x, y, column, color, width) {
    context.beginPath();
    points.forEach((point, index) => {
      const px = x(point[1]);
      const py = y(point[column]);
      if (index === 0) context.moveTo(px, py); else context.lineTo(px, py);
    });
    context.strokeStyle = color;
    context.lineWidth = width;
    context.stroke();
  }

  function drawBand(context, points, x, y) {
    context.beginPath();
    points.forEach((point, index) => {
      const px = x(point[1]);
      const py = y(point[5]);
      if (index === 0) context.moveTo(px, py); else context.lineTo(px, py);
    });
    for (let index = points.length - 1; index >= 0; index -= 1) {
      const point = points[index];
      context.lineTo(x(point[1]), y(point[4]));
    }
    context.closePath();
    context.fillStyle = "rgba(147, 197, 253, 0.52)";
    context.fill();
  }

  function drawCurve(canvas, points) {
    const viewportWidth = Math.max(0, canvas.parentElement?.clientWidth || 0);
    const density = points.length >= 720 ? 4.4 : points.length >= 240 ? 7.2 : points.length >= 96 ? 5.4 : 4.2;
    const minimumWidth = points.length >= 240 ? 1600 : Math.max(420, viewportWidth);
    const width = Math.max(minimumWidth, Math.min(4800, 112 + points.length * density));
    const height = 360;
    const dpr = Math.min(2, Math.max(1, window.devicePixelRatio || 1));
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const context = canvas.getContext("2d");
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, height);
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, width, height);

    const margin = { top: 25, right: 26, bottom: 48, left: 62 };
    const plotWidth = width - margin.left - margin.right;
    const plotHeight = height - margin.top - margin.bottom;
    const horizons = points.map((point) => Number(point[1]));
    const values = points.flatMap((point) => [Number(point[2]), Number(point[3]), Number(point[4]), Number(point[5])]).filter(Number.isFinite);
    const minHorizon = Math.min(...horizons);
    const maxHorizon = Math.max(...horizons);
    const maxValue = Math.max(Number(DATA.capacity_kw || 0), ...values, 1) * 1.06;
    const x = (value) => margin.left + (maxHorizon === minHorizon ? plotWidth / 2 : ((value - minHorizon) / (maxHorizon - minHorizon)) * plotWidth);
    const y = (value) => margin.top + plotHeight - Math.max(0, Math.min(maxValue, value)) / maxValue * plotHeight;

    context.font = "12px PingFang SC, sans-serif";
    context.fillStyle = "#334155";
    context.strokeStyle = "#d7e4ec";
    context.lineWidth = 1;
    for (let tick = 0; tick <= 4; tick += 1) {
      const value = maxValue * tick / 4;
      const py = y(value);
      context.beginPath(); context.moveTo(margin.left, py); context.lineTo(width - margin.right, py); context.stroke();
      context.fillText(`${value.toFixed(0)}`, 8, py + 4);
    }
    const tickCount = Math.min(8, Math.max(2, Math.ceil(points.length / 80)));
    for (let tick = 0; tick <= tickCount; tick += 1) {
      const value = minHorizon + (maxHorizon - minHorizon) * tick / tickCount;
      const px = x(value);
      context.beginPath(); context.moveTo(px, margin.top); context.lineTo(px, margin.top + plotHeight); context.stroke();
      const label = value >= 60 ? `${(value / 60).toFixed(value % 60 ? 1 : 0)}h` : `${value.toFixed(0)}m`;
      context.fillText(label, px - 11, height - 23);
    }
    context.strokeStyle = "#5a7182";
    context.beginPath(); context.moveTo(margin.left, margin.top); context.lineTo(margin.left, margin.top + plotHeight); context.lineTo(width - margin.right, margin.top + plotHeight); context.stroke();
    context.fillStyle = "#334155";
    context.fillText("发报后的预测时域", Math.max(margin.left, width / 2 - 50), height - 7);
    context.save(); context.translate(16, margin.top + plotHeight / 2 + 24); context.rotate(-Math.PI / 2); context.fillText("功率 (kW)", 0, 0); context.restore();
    drawBand(context, points, x, y);
    drawLine(context, points, x, y, 2, "#111827", 1.75);
    drawLine(context, points, x, y, 3, "#b91c1c", 1.55);
    if (points.length <= 16) {
      points.forEach((point) => {
        context.beginPath(); context.arc(x(point[1]), y(point[2]), 3, 0, Math.PI * 2); context.fillStyle = "#111827"; context.fill();
        context.beginPath(); context.arc(x(point[1]), y(point[3]), 3, 0, Math.PI * 2); context.fillStyle = "#b91c1c"; context.fill();
      });
    }
    canvas.__curve = { points, x, y, width, height };
  }

  function clearCurveCanvas(browser) {
    const canvas = browser.querySelector("canvas");
    if (!canvas) return;
    canvas.__curve = null;
    canvas.width = 1;
    canvas.height = 1;
    canvas.style.width = "1px";
    canvas.style.height = "1px";
  }

  function clearCurveReadout(browser) {
    browser.querySelector("[data-curve-range]").textContent = "未加载";
    browser.querySelector("[data-curve-count]").textContent = "未加载";
    browser.querySelector("[data-curve-completeness]").textContent = "未加载";
    browser.querySelector("[data-curve-accuracy]").textContent = "未加载";
    browser.querySelector("[data-curve-samples]").textContent = "";
    browser.querySelector("[data-curve-readout]").textContent = "移动光标可读取单点值。";
  }

  function updateReadout(browser, index) {
    const curve = browser.querySelector("canvas")?.__curve;
    const readout = browser.querySelector("[data-curve-readout]");
    if (!curve || !readout || index < 0) return;
    const point = curve.points[index];
    readout.textContent = `${displayTime(point[0])} | ${point[1]} min | 实际 ${formatNumber(point[2])} kW | 预测 ${formatNumber(point[3])} kW | P10-P90 ${formatNumber(point[4])}-${formatNumber(point[5])} kW`;
  }

  function wireCanvasHover(browser) {
    const canvas = browser.querySelector("canvas");
    if (!canvas || canvas.dataset.hoverBound === "true") return;
    canvas.dataset.hoverBound = "true";
    canvas.addEventListener("pointermove", (event) => {
      const curve = canvas.__curve;
      if (!curve) return;
      const rect = canvas.getBoundingClientRect();
      const localX = (event.clientX - rect.left) * canvas.width / rect.width / Math.min(2, Math.max(1, window.devicePixelRatio || 1));
      let nearestIndex = 0;
      let nearestDistance = Number.POSITIVE_INFINITY;
      curve.points.forEach((point, index) => {
        const distance = Math.abs(curve.x(point[1]) - localX);
        if (distance < nearestDistance) { nearestDistance = distance; nearestIndex = index; }
      });
      updateReadout(browser, nearestIndex);
    });
  }

  async function renderCurve(browser, entry) {
    const requestId = (browser.__curveRenderRequest || 0) + 1;
    browser.__curveRenderRequest = requestId;
    const status = browser.querySelector("[data-curve-status]");
    clearCurveCanvas(browser);
    status.textContent = "正在加载本地曲线分片...";
    try {
      const loaded = CURVE_PARTS[entry.scale]?.[entry.issue_date];
      if (!loaded) await loadScript(entry.part);
      if (browser.__curveRenderRequest !== requestId) return;
      const part = CURVE_PARTS[entry.scale]?.[entry.issue_date];
      const points = part?.issues?.[entry.issue_time];
      if (!Array.isArray(points) || !points.length) throw new Error("曲线分片缺少选中发报的数据");
      const canvas = browser.querySelector("canvas");
      drawCurve(canvas, points);
      wireCanvasHover(browser);
      const metric = localCurveMetric(points);
      browser.querySelector("[data-curve-issue]").textContent = displayTime(entry.issue_time);
      browser.querySelector("[data-curve-range]").textContent = `${displayTime(points[0][0])} 至 ${displayTime(points[points.length - 1][0])}`;
      browser.querySelector("[data-curve-count]").textContent = `${entry.point_count} 点`;
      const expected = Number(entry.expected_point_count);
      browser.querySelector("[data-curve-completeness]").textContent = Number.isFinite(expected) && expected > 0
        ? `${entry.point_count}/${expected} 点${entry.is_complete ? "，完整" : "，边界截断"}`
        : `${entry.point_count} 点`;
      browser.querySelector("[data-curve-accuracy]").textContent = metric.accuracy === null ? "N/A" : formatPercent(metric.accuracy);
      browser.querySelector("[data-curve-samples]").textContent = `${metric.count} 个发电时段点`;
      updateReadout(browser, 0);
      status.textContent = "单次发报曲线诊断。该曲线不重算或替代华东地区规则、最近可用预测和共同测试集指标。";
    } catch (error) {
      if (browser.__curveRenderRequest !== requestId) return;
      clearCurveCanvas(browser);
      clearCurveReadout(browser);
      status.textContent = error.message || "本地曲线分片加载失败。";
    }
  }

  function nearestIssue(entries, time) {
    const exact = entries.find((entry) => issueClock(entry.issue_time) === time);
    if (exact || !time) return exact || entries[0];
    const [hour, minute] = time.split(":").map(Number);
    const target = hour * 60 + minute;
    return entries.reduce((best, entry) => {
      const [entryHour, entryMinute] = issueClock(entry.issue_time).split(":").map(Number);
      const distance = Math.abs(entryHour * 60 + entryMinute - target);
      const [bestHour, bestMinute] = issueClock(best.issue_time).split(":").map(Number);
      const bestDistance = Math.abs(bestHour * 60 + bestMinute - target);
      return distance < bestDistance ? entry : best;
    }, entries[0]);
  }

  function selectCurveEntry(browser, entry) {
    const state = browser.__curveState;
    if (!state || !entry) return;
    state.selected = entry;
    const dayEntries = state.entries.filter((item) => item.issue_date === entry.issue_date);
    const position = Math.max(0, dayEntries.findIndex((item) => item.issue_time === entry.issue_time));
    state.dateSelect.value = entry.issue_date;
    state.timeInput.value = issueClock(entry.issue_time);
    state.position.max = String(Math.max(0, dayEntries.length - 1));
    state.position.value = String(position);
    state.previous.disabled = state.entries.findIndex((item) => item.issue_time === entry.issue_time) <= 0;
    state.next.disabled = state.entries.findIndex((item) => item.issue_time === entry.issue_time) >= state.entries.length - 1;
    renderCurve(browser, entry);
  }

  function releaseCurveBrowser(browser) {
    browser.__curveInitRequest = (browser.__curveInitRequest || 0) + 1;
    browser.__curveRenderRequest = (browser.__curveRenderRequest || 0) + 1;
    clearCurveCanvas(browser);
  }

  function syncCurveBrowsers(activePanelId) {
    document.querySelectorAll("[data-curve-browser]").forEach((browser) => {
      const panel = browser.closest("[role=tabpanel]");
      if (panel?.id === activePanelId) initCurveBrowser(browser);
      else releaseCurveBrowser(browser);
    });
  }

  async function initCurveBrowser(browser) {
    if (browser.__curveState) {
      renderCurve(browser, browser.__curveState.selected);
      return;
    }
    const requestId = (browser.__curveInitRequest || 0) + 1;
    browser.__curveInitRequest = requestId;
    const status = browser.querySelector("[data-curve-status]");
    const scale = browser.dataset.scale;
    const asset = DATA.assets?.curves?.[scale];
    if (!asset?.index) {
      status.textContent = "曲线索引未生成。";
      return;
    }
    status.textContent = "正在加载发报索引...";
    try {
      if (!CURVE_INDEX[scale]) await loadScript(asset.index);
      if (browser.__curveInitRequest !== requestId) return;
      const index = CURVE_INDEX[scale];
      const entries = normalizeCurveEntries(index).sort((a, b) => String(a.issue_time).localeCompare(String(b.issue_time)));
      if (!entries.length) throw new Error("曲线索引不含可浏览发报");
      const byTime = new Map(entries.map((entry) => [entry.issue_time, entry]));
      const dateSelect = browser.querySelector("[data-curve-date]");
      const timeInput = browser.querySelector("[data-curve-issue-time]");
      const position = browser.querySelector("[data-curve-position]");
      const previous = browser.querySelector("[data-curve-prev]");
      const next = browser.querySelector("[data-curve-next]");
      const viewport = browser.querySelector(".curve-viewport");
      const defaultEntry = byTime.get(index.default_issue_time) || entries[Math.floor(entries.length / 2)];
      browser.__curveState = { entries, byTime, dateSelect, timeInput, position, previous, next, viewport, selected: defaultEntry };
      setOptions(dateSelect, distinctDates(entries), defaultEntry.issue_date, (value) => value);
      dateSelect.addEventListener("change", () => {
        const dayEntries = entries.filter((entry) => entry.issue_date === dateSelect.value);
        selectCurveEntry(browser, dayEntries[0]);
      });
      timeInput.addEventListener("change", () => {
        const dayEntries = entries.filter((entry) => entry.issue_date === dateSelect.value);
        selectCurveEntry(browser, nearestIssue(dayEntries, timeInput.value));
      });
      position.addEventListener("input", () => {
        const dayEntries = entries.filter((entry) => entry.issue_date === dateSelect.value);
        const entry = dayEntries[Number(position.value)];
        if (entry) timeInput.value = issueClock(entry.issue_time);
      });
      position.addEventListener("change", () => {
        const dayEntries = entries.filter((entry) => entry.issue_date === dateSelect.value);
        selectCurveEntry(browser, dayEntries[Number(position.value)]);
      });
      previous.addEventListener("click", () => {
        const current = entries.findIndex((entry) => entry.issue_time === browser.__curveState.selected.issue_time);
        selectCurveEntry(browser, entries[Math.max(0, current - 1)]);
      });
      next.addEventListener("click", () => {
        const current = entries.findIndex((entry) => entry.issue_time === browser.__curveState.selected.issue_time);
        selectCurveEntry(browser, entries[Math.min(entries.length - 1, current + 1)]);
      });
      browser.querySelector("[data-curve-scroll-left]").addEventListener("click", () => viewport.scrollBy({ left: -viewport.clientWidth * 0.85, behavior: "smooth" }));
      browser.querySelector("[data-curve-scroll-right]").addEventListener("click", () => viewport.scrollBy({ left: viewport.clientWidth * 0.85, behavior: "smooth" }));
      selectCurveEntry(browser, defaultEntry);
    } catch (error) {
      if (browser.__curveInitRequest !== requestId) return;
      clearCurveCanvas(browser);
      clearCurveReadout(browser);
      status.textContent = error.message || "本地曲线索引加载失败。";
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    initLightbox();
    initHorizonTables();
  });
})();
