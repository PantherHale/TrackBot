/* TrackBot Studio: Runs page. All runs, per-run actions, and a side by side comparison. */
"use strict";

/* One reusable dialog: fields = [{id, label, type, value, options?, min?, max?}] */
function openDialog({ title, text, fields, okLabel, onOk }) {
  const dlg = $("dlg"), box = $("dlgFields");
  setText($("dlgTitle"), title); setText($("dlgText"), text || ""); setText($("dlgOk"), okLabel);
  box.replaceChildren();
  const inputs = {};
  for (const fd of fields) {
    const lab = el("label", "field"); lab.appendChild(el("span", "fieldlabel", fd.label));
    let inp;
    if (fd.type === "select") {
      inp = el("select", "select");
      for (const [v, t] of fd.options) { const o = el("option", "", t); o.value = v; inp.appendChild(o); }
    } else { inp = el("input", "input mono"); inp.type = "number"; if (fd.min !== undefined) inp.min = fd.min; if (fd.max !== undefined) inp.max = fd.max; inp.step = "1"; }
    inp.value = fd.value; lab.appendChild(inp); box.appendChild(lab); inputs[fd.id] = inp;
  }
  const done = () => { dlg.close(); $("dlgForm").onsubmit = null; };
  $("dlgCancel").onclick = done;
  $("dlgForm").onsubmit = async (e) => {
    e.preventDefault();
    const vals = {}; for (const k in inputs) vals[k] = inputs[k].value;
    $("dlgOk").disabled = true;
    try { await onOk(vals); done(); } catch (err) { toast(err.message, "error"); }
    finally { $("dlgOk").disabled = false; }
  };
  dlg.showModal();
  const first = box.querySelector("input,select"); if (first) first.focus();
}

const Runs = (() => {
  const picked = [];                        // run names ticked for comparison (max 4)
  const cache = new Map();                  // run name -> {rows, since}
  let cmpMetric = "progress", fetching = false;
  const chart = new Chart($("chCompare"), { label: "Learning curves of the selected runs", yFormat: pctFmt, axisFormat: pctAxis, yMin: 0, yMax: 1.04, emptyText: "Waiting for data" });

  /* ---------- table ---------- */
  function bestTimes() {
    const groups = new Map();
    for (const r of state.runs) {
      const t = r.status && r.status.best_time_s;
      if (!isNum(t)) continue;
      const key = (r.status.env || "sim") + "|" + trackLabelOf(r);
      groups.set(key, Math.min(groups.get(key) ?? Infinity, t));
    }
    return groups;
  }
  function renderTable() {
    const body = $("runsBody");
    const open = document.activeElement && body.contains(document.activeElement) ? document.activeElement.dataset.key : null;
    body.replaceChildren();
    $("runsEmpty").hidden = state.runs.length > 0;
    const best = bestTimes();
    for (const r of state.runs) {
      const st = r.status || {}, tr = el("tr");
      if (picked.includes(r.name)) tr.className = "picked";
      const cbTd = el("td", "cb"), cb = el("input"); cb.type = "checkbox"; cb.checked = picked.includes(r.name);
      cb.setAttribute("aria-label", "Compare " + r.name); cb.dataset.key = "cb:" + r.name;
      cb.addEventListener("change", () => toggle(r.name, cb));
      cbTd.appendChild(cb);
      const nameTd = el("td", "name"); const nb = el("button", "linkbtn", r.name); nb.type = "button"; nb.title = "Open in Control"; nb.dataset.key = "n:" + r.name;
      nb.addEventListener("click", () => { selectRun(r.name); goto("control"); pollRuns(); });
      nameTd.appendChild(nb);
      const stTd = el("td"), sp = el("span", "state"); const [txt, live] = runStateText(r);
      sp.append(el("span", "dot" + (live ? " live" : "")), document.createTextNode(txt.split(",")[0]));
      stTd.appendChild(sp);
      const algo = algoOf(st.config), tl = trackLabelOf(r);
      const timeTd = el("td", "num");
      if (isNum(st.best_time_s)) timeTd.appendChild(timeFig(st.best_time_s, st.best_time_s === best.get((st.env || "sim") + "|" + tl) ? "best" : ""));
      else timeTd.appendChild(el("span", "muted", "–"));
      const age = secondsSince(st.updated);
      const acts = el("td", "acts");
      const mk = (label, fn, disabled, why) => { const b = el("button", "btn small", label); b.type = "button"; b.disabled = !!disabled; if (why && disabled) b.title = why; b.dataset.key = label + ":" + r.name; b.addEventListener("click", fn); return b; };
      const isSim = (st.env || "sim") === "sim";
      if (r.active) acts.appendChild(mk(r.stop_requested ? "Stopping" : "Stop", () => stop(r), r.stop_requested));
      else acts.appendChild(mk("Continue", () => doContinue(r), !r.has_last, "No saved brain yet"));
      acts.appendChild(mk("Exam", () => doExam(r), !r.has_best || !isSim, !isSim ? "Exams run in the simulator" : "An exam needs a best brain, saved when a test attempt beats the record"));
      acts.appendChild(mk("Duplicate", () => Train.duplicate(r)));
      acts.appendChild(mk("Delete", () => doDelete(r), r.active, "Stop it first"));
      tr.append(cbTd, nameTd, el("td", "", envLabel(st.env || "sim")), el("td", "", tl), el("td", "algocell", algo.name.replace(/-/g, "‑")), stTd,
        el("td", "num", fmtInt(st.episodes)), el("td", "num", fmtInt(st.finishes)), timeTd, el("td", "num muted", age === null ? "–" : fmtAgo(age)), acts);
      body.appendChild(tr);
    }
    if (open) { const again = body.querySelector(`[data-key="${CSS.escape(open)}"]`); if (again) again.focus(); }
  }

  /* ---------- actions ---------- */
  async function stop(r) {
    try { const res = await api("POST", `/api/run/${encodeURIComponent(r.name)}/stop`, {}); toast(res.message || "Stop requested.", "ok"); r.stop_requested = true; renderTable(); pollRuns(); }
    catch (e) { toast(e.message, "error"); }
  }
  function doContinue(r) {
    openDialog({
      title: `Continue ${r.name}`, text: "Picks up from the last saved brain and keeps adding attempts to the same run.",
      fields: [{ id: "minutes", label: "Minutes to train", type: "number", value: "30", min: 1, max: 600 }], okLabel: "Continue training",
      onOk: async (v) => {
        const m = Number(v.minutes);
        if (!Number.isInteger(m) || m < 1 || m > 600) throw new Error("Minutes must be a whole number from 1 to 600.");
        const res = await api("POST", `/api/run/${encodeURIComponent(r.name)}/continue`, { minutes: m });
        toast(`Continuing "${r.name}" for ${m} min.`, "ok", { label: "Watch it", run: () => { selectRun(r.name); goto("control"); } });
        if (res.warning) toast(res.warning, "warn");
        pollJobs(); pollRuns();
      },
    });
  }
  async function doExam(r) {
    let tracks = [];
    try { tracks = await getTracks(); } catch (e) { toast(e.message, "error"); return; }
    const cfgTrack = r.status && r.status.config && r.status.config.track !== undefined ? String(r.status.config.track) : "0";
    openDialog({
      title: `Exam for ${r.name}`, text: "Drives the best saved brain 10 times with no random buttons and compares it with a simple hand-written driver.",
      fields: [{ id: "track", label: "Track", type: "select", value: tracks.some((t) => t.id === cfgTrack) ? cfgTrack : "0", options: tracks.map((t) => [t.id, t.name]) }],
      okLabel: "Run exam",
      onOk: async (v) => { await api("POST", `/api/run/${encodeURIComponent(r.name)}/exam`, { track: v.track }); toast(`Exam started for "${r.name}". See Jobs for the output.`, "ok", { label: "Open jobs", run: () => goto("jobs") }); pollJobs(); },
    });
  }

  function doDelete(r) {
    openDialog({
      title: `Delete ${r.name}?`, text: "The run moves to the hidden .trash folder inside runs. You can move it back from there by hand.",
      fields: [], okLabel: "Delete run",
      onOk: async () => {
        const res = await api("POST", `/api/run/${encodeURIComponent(r.name)}/delete`, {});
        toast(res.message || "Deleted.", "ok");
        const i = picked.indexOf(r.name); if (i >= 0) picked.splice(i, 1);
        if (state.run === r.name) state.run = null;
        pollRuns();
      },
    });
  }

  /* ---------- compare ---------- */
  function toggle(name, cb) {
    const i = picked.indexOf(name);
    if (i >= 0) picked.splice(i, 1);
    else if (picked.length >= 4) { cb.checked = false; toast("Compare up to four runs at a time.", "warn"); return; }
    else picked.push(name);
    renderTable(); renderCompare(true);
  }
  async function fetchRows(name) {
    const c = cache.get(name) || { rows: [], since: 0 };
    const res = await fetch(`/api/run/${encodeURIComponent(name)}/metrics?since=${c.since}`, { cache: "no-store" });
    if (!res.ok) return;
    const rows = await res.json(), next = parseInt(res.headers.get("X-Next-Since"), 10);
    if (Number.isFinite(next) && next < c.since) { c.rows = []; c.since = 0; }
    else { for (const r of rows) if (r && isNum(r.episode)) c.rows.push(r); if (Number.isFinite(next)) c.since = next; }
    cache.set(name, c);
  }
  async function refreshCompare() {
    if (fetching) return; fetching = true;
    try {
      for (const n of picked) { const r = runByName(n); if (!cache.has(n) || (r && r.active)) await fetchRows(n); }
    } catch (e) { /* offline: the side bar says so */ }
    finally { fetching = false; }
    renderCompare(false);
  }
  const cmpRows = (n) => (cache.get(n) || { rows: [] }).rows;

  function renderCompare(fetchNow) {
    for (let i = picked.length - 1; i >= 0; i--) if (!runByName(picked[i])) picked.splice(i, 1);
    const ok = picked.length >= 2;
    $("chCompare").hidden = !ok; $("cmpTable").hidden = !ok; $("cmpCaption").hidden = !ok;
    $("cmpHint").hidden = ok && !tracksDiffer();
    setText($("cmpHint"), !ok ? (picked.length ? "Tick one more run to compare." : "Tick two to four runs above.") : "These runs used different tracks or environments, so treat the comparison with care.");
    if (!ok) { buildLegend($("cmpLegend"), []); return; }
    if (fetchNow && picked.some((n) => !cache.has(n))) { refreshCompare(); return; }
    const series = picked.map((n, i) => {
      const pts = metricPoints(cmpRows(n), cmpMetric, false);
      return { name: n, kind: "line", color: RUN_HUES[i], width: 2, points: rolling(pts, AVG_WINDOW), tip: true, format: cmpMetric === "progress" ? pctFmt : fmtNum };
    });
    chart.opts.yMin = cmpMetric === "progress" ? 0 : undefined; chart.opts.yMax = cmpMetric === "progress" ? 1.04 : undefined;
    chart.opts.yFormat = cmpMetric === "progress" ? pctFmt : fmtNum; chart.opts.axisFormat = cmpMetric === "progress" ? pctAxis : axisNum;
    chart.opts.robust = cmpMetric === "reward";
    chart.setSeries(series, `Average of ${AVG_WINDOW} attempts for ${picked.join(", ")}.`);
    buildLegend($("cmpLegend"), picked.map((n, i) => ({ text: n, color: RUN_HUES[i], cls: "fat" })));
    renderCmpTable();
  }
  function tracksDiffer() {
    const keys = new Set(picked.map((n) => { const r = runByName(n); return r ? (r.status.env || "sim") + trackLabelOf(r) : ""; }));
    return keys.size > 1;
  }
  function renderCmpTable() {
    const t = $("cmpTable"); t.replaceChildren();
    const info = picked.map((n) => {
      const r = runByName(n), st = r.status || {}, rows = cmpRows(n), train = rows.filter((x) => !x.eval);
      const lastN = train.slice(-AVG_WINDOW);
      const firstFin = rows.find((x) => x.finished);
      const last = rows[rows.length - 1];
      return {
        name: n, algo: algoOf(st.config).name, track: envLabel(st.env || "sim") + ", " + trackLabelOf(r),
        episodes: isNum(st.episodes) ? st.episodes : rows.length, finishes: isNum(st.finishes) ? st.finishes : rows.filter((x) => x.finished).length,
        bestTime: isNum(st.best_time_s) ? st.best_time_s : null, bestProg: isNum(st.best_progress) ? st.best_progress : null,
        avgProg: lastN.length ? lastN.reduce((a, x) => a + (x.progress || 0), 0) / lastN.length : null,
        avgRew: lastN.length ? lastN.reduce((a, x) => a + (x.reward || 0), 0) / lastN.length : null,
        firstFin: firstFin ? firstFin.episode + 1 : null,
        sps: last && last.wall_s > 0 ? last.total_steps / last.wall_s : null,
      };
    });
    const head = el("tr"); head.appendChild(el("th", "", "Measure"));
    picked.forEach((n, i) => { const th = el("th"); const sw = el("i", "sw fat"); sw.style.background = RUN_HUES[i]; th.append(sw, document.createTextNode(n)); head.appendChild(th); });
    const thead = el("thead"); thead.appendChild(head); t.appendChild(thead);
    const tb = el("tbody");
    const lead = (vals, better) => { const ok = vals.filter(isNum); if (ok.length < 2) return null; return better === "max" ? Math.max(...ok) : Math.min(...ok); };
    const add = (label, key, fmt, better, timing) => {
      const tr = el("tr"); tr.appendChild(el("td", "", label));
      const vals = info.map((x) => x[key]); const L = better ? lead(vals, better) : null;
      info.forEach((x) => {
        const v = x[key], td = el("td");
        if (timing) { if (isNum(v)) td.appendChild(timeFig(v, L !== null && v === L ? "best" : "")); else td.textContent = "–"; }
        else { td.textContent = isNum(v) || typeof v === "string" ? fmt(v) : "–"; if (L !== null && v === L) td.className = "lead"; }
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    };
    add("Algorithm", "algo", String); add("Environment and track", "track", String);
    add("Attempts", "episodes", fmtInt); add("Finishes", "finishes", fmtInt, "max");
    add("Best time", "bestTime", fmtTime, "min", true);
    add("Best progress", "bestProg", fmtPct, "max");
    add(`Average progress, last ${AVG_WINDOW} attempts`, "avgProg", fmtPct, "max");
    add(`Average reward, last ${AVG_WINDOW} attempts`, "avgRew", fmtNum, "max");
    add("Attempts until the first finish", "firstFin", fmtInt, "min");
    add("Steps per second", "sps", fmtInt, "max");
    t.appendChild(tb);
  }
  for (const b of document.querySelectorAll("#cmpToggle .segbtn")) b.addEventListener("click", () => {
    cmpMetric = b.dataset.metric;
    for (const x of document.querySelectorAll("#cmpToggle .segbtn")) x.setAttribute("aria-pressed", String(x === b));
    renderCompare(false);
  });

  function select(names) { picked.length = 0; for (const n of names.slice(0, 4)) picked.push(n); renderTable(); renderCompare(true); }

  let lastSig = "";
  Studio.on("runs", () => {
    if (currentPage !== "runs") return;
    const sig = JSON.stringify(state.runs.map((r) => [r.name, r.active, r.stop_requested, r.has_best, r.has_last, r.status && r.status.episodes, r.status && r.status.state, r.status && r.status.best_time_s, Math.floor((secondsSince(r.status && r.status.updated) || 0) / 30)])) + picked.join();
    if (sig !== lastSig) { lastSig = sig; renderTable(); }
    if (picked.length >= 2 && picked.some((n) => (runByName(n) || {}).active)) refreshCompare();
  });
  Studio.on("page", (n) => { if (n === "runs") { lastSig = ""; renderTable(); renderCompare(true); } });
  return { select, stop, doContinue, doExam, doDelete };
})();
