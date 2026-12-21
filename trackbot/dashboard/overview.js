/* TrackBot Studio: Overview page (one selected run). */
"use strict";

const Overview = (() => {
  let metric = "progress";
  const main = new Chart($("chMain"), { label: "Learning curve", yFormat: pctFmt, axisFormat: pctAxis, yMin: 0, yMax: 1.04, emptyText: "The curve appears after the first attempt" });
  const lossChart = new Chart($("chLoss"), { label: "Training loss", yFormat: fmtNum, robust: true, pad: { l: 44 }, emptyText: "Loss appears once learning starts" });
  const qChart = new Chart($("chQ"), { label: "Mean Q value", yFormat: fmtNum, robust: true, pad: { l: 44 }, emptyText: "Q appears once learning starts" });

  const CAPTIONS = {
    progress: "Each dot is one attempt, the line is the average of the last 20. Good: the line climbs toward 100%, which means the car finishes the lap.",
    reward: "Reward is the score of each attempt. Good: the average line climbs and stays up. It can dip when the driver tries something new.",
  };

  function curveSeries(rows) {
    const key = metric;
    const f = metric === "progress" ? pctFmt : fmtNum;
    const train = metricPoints(rows, key, false);
    return [
      { name: "Attempt", kind: "dots", color: CC.raw, alpha: 0.55, radius: 1.8, points: train, format: f },
      { name: "Average of " + AVG_WINDOW, kind: "line", color: CC.accent, width: 2.25, points: rolling(train, AVG_WINDOW), tip: true, format: f },
      { name: "Exam", kind: "marks", color: CC.text2, points: metricPoints(rows, key, true), tip: true, format: f },
    ];
  }
  function reloadMain(rows) {
    main.opts.yMin = metric === "progress" ? 0 : undefined;
    main.opts.yMax = metric === "progress" ? 1.04 : undefined;
    main.opts.yFormat = metric === "progress" ? pctFmt : fmtNum;
    main.opts.axisFormat = metric === "progress" ? pctAxis : axisNum;
    main.opts.robust = metric === "reward";
    const avg = rolling(metricPoints(rows, metric, false), AVG_WINDOW);
    const last = avg[avg.length - 1];
    main.setSeries(curveSeries(rows), last ? `Average of the last ${AVG_WINDOW} attempts is ${metric === "progress" ? fmtPct(last.y) : fmtNum(last.y)} after ${fmtInt(rows.length)} attempts.` : "No data yet.");
    setText($("curveCaption"), CAPTIONS[metric]);
    buildLegend($("curveLegend"), [
      { text: "Attempt", color: CC.raw, cls: "dot-sw" },
      { text: "Average of " + AVG_WINDOW, color: CC.accent, cls: "fat" },
      { text: "Exam", color: CC.text2, cls: "ring" },
    ]);
  }

  /* ---------- stats ---------- */
  function setStat(id, value, comp) {
    const v = $(id), c = $(id + "C");
    if (typeof value === "string") setText(v, value);
    if (comp instanceof Node) c.replaceChildren(comp);
    else if (Array.isArray(comp)) c.replaceChildren(...comp);
    else setText(c, comp === "" || comp === undefined ? " " : comp);
  }
  const txt = (t) => document.createTextNode(t);

  function renderStats() {
    const run = currentRun();
    const st = (run && run.status) || {}, cfg = st.config || {}, rows = state.rows;
    const last = rows[rows.length - 1];
    const train = rows.filter((r) => !r.eval);
    const an = analyze(rows);

    const episodes = isNum(st.episodes) ? st.episodes : (last ? last.episode + 1 : 0);
    const steps = isNum(st.total_steps) ? st.total_steps : (last ? last.total_steps : 0);
    const finishes = isNum(st.finishes) ? st.finishes : rows.filter((r) => r.finished).length;
    const bestTime = isNum(st.best_time_s) ? st.best_time_s : an.best;

    const recent10 = last && isNum(last.wall_s) ? rows.filter((r) => r.wall_s >= last.wall_s - 600).length : null;
    setStat("sEpisodes", fmtInt(episodes), recent10 !== null ? `${fmtInt(recent10)} in the last 10 min` : "");

    const tail = rows.slice(-50);
    const avgSteps = tail.length ? tail.reduce((a, r) => a + (r.steps || 0), 0) / tail.length : null;
    setStat("sSteps", fmtInt(steps), avgSteps !== null ? `${fmtInt(avgSteps)} per attempt, last ${tail.length}` : "");

    const w = AVG_WINDOW, a = train.slice(-w), b = train.slice(-2 * w, -w);
    const nf = (list) => list.filter((r) => r.finished).length;
    setStat("sFinish", fmtInt(finishes), a.length ? (b.length ? `${nf(a)} of last ${a.length}, ${nf(b)} of the ${b.length} before` : `${nf(a)} of last ${a.length}`) : "");

    const bestEl = $("sBest");
    bestEl.className = "stat-v time" + (isNum(bestTime) ? " t-best" : "");
    if (isNum(bestTime)) {
      let comp;
      if (an.prevBest !== null && an.best === bestTime) comp = [deltaFig(bestTime - an.prevBest, "up"), txt(" vs previous best")];
      else comp = isNum(bestTime) && an.best === null ? "from the run summary" : "first finish";
      setStat("sBest", fmtTime(bestTime), comp);
    } else setStat("sBest", "–", "no finish yet");

    const lt = train[train.length - 1];
    const eps = lt && isNum(lt.epsilon) ? lt.epsilon : null;
    setStat("sEps", eps !== null ? fmtPct(eps) : "–", eps !== null && isNum(cfg.eps_start) ? `epsilon, from ${fmtPct(cfg.eps_start)} to ${fmtPct(cfg.eps_end)}` : "");

    let sps = null, whole = null;
    if (rows.length >= 2) {
      const x = rows[Math.max(0, rows.length - 31)];
      const dt = last.wall_s - x.wall_s, ds = last.total_steps - x.total_steps;
      if (dt > 0) sps = ds / dt;
      if (last.wall_s > 0) whole = last.total_steps / last.wall_s;
    }
    setStat("sSps", sps === null ? "–" : fmtInt(sps), whole !== null ? `${fmtInt(whole)} over the whole run` : "");
  }

  /* ---------- exam history ---------- */
  function renderExams() {
    const ul = $("examList");
    ul.replaceChildren();
    const exams = state.rows.filter((r) => r.eval);
    setText($("examMeta"), exams.length ? `${exams.length} so far` : " ");
    if (!exams.length) { ul.appendChild(el("li", "empty-note", "The first exam runs after 10 attempts.")); return; }
    const times = exams.filter((r) => r.finished && isNum(r.race_time_s)).map((r) => r.race_time_s);
    const bestExam = times.length ? Math.min(...times) : null;
    const items = [];
    let prevTime = null;
    for (const r of exams) {
      const fin = r.finished && isNum(r.race_time_s);
      let kind = "", delta = null;
      if (fin) {
        if (prevTime !== null) delta = r.race_time_s - prevTime;
        if (r.race_time_s === bestExam) kind = "best";
        else if (delta !== null && delta < 0) kind = "up";
        prevTime = r.race_time_s;
      }
      items.push({ r, fin, kind, delta });
    }
    for (const it of items.reverse().slice(0, 40)) {
      const li = el("li", "exam");
      li.appendChild(el("span", "ep", `Attempt ${it.r.episode} · ${fmtPct(it.r.progress)}`));
      const fig = el("span", "fig");
      if (it.fin) {
        fig.appendChild(timeFig(it.r.race_time_s, it.kind));
        if (it.delta !== null && it.delta !== 0) { fig.appendChild(txt(" ")); fig.appendChild(deltaFig(it.delta, it.delta < 0 ? "up" : "")); }
      } else fig.appendChild(el("span", "muted mono", "no finish"));
      li.appendChild(fig);
      const bar = el("div", "bar"), fill = el("i");
      fill.style.width = Math.min(100, Math.max(0, (it.r.progress || 0) * 100)) + "%";
      bar.appendChild(fill); li.appendChild(bar);
      ul.appendChild(li);
    }
  }

  /* ---------- recent attempts ---------- */
  function renderRecent() {
    const body = $("recentBody");
    body.replaceChildren();
    const an = analyze(state.rows);
    for (const r of state.rows.slice(-15).reverse()) {
      const tr = el("tr");
      const ep = el("td", "mono", String(r.episode));
      if (r.eval) ep.appendChild(el("span", "tag", "exam"));
      const pc = el("td"), pb = el("div", "pbar"), track = el("span"), fill = el("i");
      fill.style.width = Math.min(100, Math.max(0, (r.progress || 0) * 100)) + "%";
      track.appendChild(fill); pb.append(track, el("b", "", fmtPct(r.progress))); pc.appendChild(pb);
      const tm = el("td", "num");
      if (r.finished && isNum(r.race_time_s)) tm.appendChild(timeFig(r.race_time_s, timeKind(r, an))); else tm.appendChild(el("span", "muted", "–"));
      tr.append(ep, pc, el("td", "num", fmtNum(r.reward)), tm, el("td", "num", r.eval ? "none" : fmtPct(r.epsilon)));
      body.appendChild(tr);
    }
  }

  /* ---------- settings summary ---------- */
  const NOT_SETTINGS = new Set(["env", "track", "seed", "resume", "brain_only", "algorithm"]);
  function renderSettings() {
    const run = currentRun();
    const st = (run && run.status) || {}, cfg = st.config || {};
    const algo = algoOf(cfg);
    setText($("ovAlgo"), algo.name);
    setText($("ovAlgoAbout"), algo.about || " ");
    const changed = $("ovChanged"); changed.replaceChildren();
    const schema = (state.schema && state.schema.settings) || [];
    const sw = (algoByKey(algo.key) || {}).switches || {};
    let n = 0;
    for (const s of schema) {
      if (NOT_SETTINGS.has(s.key) || !(s.key in cfg)) continue;
      const base = s.key in sw ? sw[s.key] : s.default;
      if (cfg[s.key] !== base) {
        n++;
        const dd = el("dd", "changed", String(cfg[s.key]));
        dd.appendChild(el("s", "", "default " + base));
        changed.append(el("dt", "", s.key), dd);
      }
    }
    if (!n) { changed.append(el("dt", "", "Everything"), el("dd", "", "at default")); }
    const info = $("ovRunInfo"); info.replaceChildren();
    const add = (k, v) => { if (v !== null && v !== undefined && v !== "") info.append(el("dt", "", k), el("dd", "", String(v))); };
    add("Environment", st.env ? envLabel(st.env) : null);
    add("Track", run ? trackLabelOf(run) : null);
    add("Started", st.started ? new Date(st.started).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" }) : null);
    const age = secondsSince(st.updated);
    add("Last update", age !== null ? fmtAgo(age) : null);
    const lastRow = state.rows[state.rows.length - 1];
    add("Training time", lastRow && isNum(lastRow.wall_s) ? fmtDuration(lastRow.wall_s) : null);
    add("Started from", cfg.resume ? String(cfg.resume).split(/[\\/]/).slice(-2).join("/") + (cfg.brain_only ? " (skill only)" : "") : "scratch");
  }

  function renderSub() {
    const run = currentRun();
    if (!run) { setText($("ovSub"), " "); return; }
    const st = run.status || {};
    setText($("ovSub"), [run.name, st.env ? envLabel(st.env) : null, trackLabelOf(run), algoOf(st.config).name].filter(Boolean).join(" · "));
  }

  function renderSmall(rows) {
    const mk = (key) => {
      const pts = metricPoints(rows, key, false);
      return [
        { name: "Raw", kind: "line", color: "#4c4c52", width: 1, points: pts },
        { name: "Average of " + AVG_WINDOW, kind: "line", color: "#d4d4d8", width: 1.75, points: rolling(pts, AVG_WINDOW), tip: true },
      ];
    };
    lossChart.setSeries(mk("loss"), "");
    qChart.setSeries(mk("q_mean"), "");
  }

  function renderAll() {
    const has = state.runs.length > 0;
    $("ovEmpty").hidden = has;
    $("ovBody").hidden = !has;
    renderSub();
    if (!has) return;
    renderStats(); renderSettings(); renderExams(); renderRecent();
    reloadMain(state.rows); renderSmall(state.rows);
  }

  for (const b of document.querySelectorAll("#curveToggle .segbtn")) {
    b.addEventListener("click", () => {
      metric = b.dataset.metric;
      for (const x of document.querySelectorAll("#curveToggle .segbtn")) x.setAttribute("aria-pressed", String(x === b));
      reloadMain(state.rows);
    });
  }
  Studio.on("rows", renderAll);
  Studio.on("run", () => { state.rows = []; renderAll(); });
  Studio.on("runs", () => { if (currentPage === "overview" || !state.runs.length) { renderSub(); $("ovEmpty").hidden = state.runs.length > 0; $("ovBody").hidden = !state.runs.length; renderStats(); renderSettings(); } });
  Studio.on("schema", () => renderSettings());
  Studio.on("status", () => { renderStats(); renderSettings(); });
  return { renderAll };
})();
