/* TrackBot Studio core: helpers, talking to the server, the page router and the
   polling loop that keeps runs, metrics, the map and jobs fresh. Plain JavaScript. */
"use strict";

/* A tiny event hub so the page files can talk without knowing each other.
   Events: "runs" "run" "rows" "map" "jobs" "page" "schema". */
const Studio = {
  handlers: {},
  on(name, fn) { (this.handlers[name] = this.handlers[name] || []).push(fn); },
  emit(name, arg) { for (const fn of this.handlers[name] || []) { try { fn(arg); } catch (e) { console.error(name, e); } } },
};
const REDUCED_MOTION = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
const POLL_MS = 2000;
const AVG_WINDOW = 20;

const $ = (id) => document.getElementById(id);
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const MINUS = "−";

/* ---- DOM helpers --------------------------------------------------- */
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = text;
  return e;
}
function svgIcon(name, cls) {
  const NS = "http://www.w3.org/2000/svg";
  const s = document.createElementNS(NS, "svg");
  s.setAttribute("class", "ic" + (cls ? " " + cls : ""));
  s.setAttribute("aria-hidden", "true");
  const u = document.createElementNS(NS, "use");
  u.setAttribute("href", "#i-" + name);
  s.appendChild(u);
  return s;
}
function setText(node, text) { if (node && node.textContent !== text) node.textContent = text; }

/* ---- number + time formats (one format each, used everywhere) -------- */
function fmtInt(n) { return isNum(n) ? Math.round(n).toLocaleString("en-US") : "–"; }
function fmtPct(f, digits = 1) { return isNum(f) ? (f * 100).toFixed(digits) + "%" : "–"; }
function fmtNum(v) {
  if (!isNum(v)) return "–";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1000) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 0.1) return v.toFixed(2);
  return v.toPrecision(2);
}
/* Timing-tower time: m:ss.cc */
function fmtTime(s) {
  if (!isNum(s)) return "–";
  const cs = Math.round(s * 100);
  const m = Math.floor(cs / 6000), r = (cs - m * 6000) / 100;
  return m + ":" + r.toFixed(2).padStart(5, "0");
}
function fmtDelta(d) {
  if (!isNum(d)) return "";
  const a = Math.abs(d);
  return (d < 0 ? MINUS : "+") + (a >= 60 ? fmtTime(a) : a.toFixed(2)) + " s";
}
function fmtDuration(s) {
  if (!isNum(s)) return "–";
  s = Math.round(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
  return h ? `${h} h ${String(m).padStart(2, "0")} min` : m ? `${m} min ${String(x).padStart(2, "0")} s` : `${x} s`;
}
function fmtAgo(sec) {
  if (!isNum(sec)) return "–";
  if (sec < 10) return "just now";
  if (sec < 90) return Math.round(sec) + " s ago";
  if (sec < 5400) return Math.round(sec / 60) + " min ago";
  if (sec < 172800) return Math.round(sec / 3600) + " h ago";
  return Math.round(sec / 86400) + " days ago";
}
function secondsSince(iso) {
  const t = Date.parse(iso);
  return isNum(t) ? Math.max(0, (Date.now() - t) / 1000) : null;
}

/* A time figure in timing-tower colors. kind: "best" (purple), "up" (green) or "" (neutral). */
function timeFig(seconds, kind, tag) {
  const s = el(tag || "span", "time" + (kind ? " t-" + kind : ""), fmtTime(seconds));
  return s;
}
function deltaFig(d, kind) {
  return el("span", "delta" + (kind ? " t-" + kind : ""), fmtDelta(d));
}

/* ---- server ---------------------------------------------------------- */
/* GET/POST JSON. POSTs carry the custom header X-TrackBot: 1 (the server refuses
   POSTs without it, which keeps other websites from controlling your trainer). */
async function api(method, url, body) {
  const opts = { method, cache: "no-store", headers: {} };
  if (method !== "GET") {
    opts.headers["X-TrackBot"] = "1";
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body || {});
  }
  let res;
  try { res = await fetch(url, opts); } catch (e) { throw new Error("Cannot reach the server. Is serve.py still running?"); }
  let data = null;
  try { data = await res.json(); } catch (e) { /* not JSON */ }
  if (!res.ok) throw new Error((data && data.error) || "HTTP " + res.status);
  return data;
}

/* ---- toasts ---------------------------------------------------------- */
function toast(text, kind, action) {
  const box = $("toasts");
  const t = el("div", "toast " + (kind || "info"));
  t.setAttribute("role", kind === "error" ? "alert" : "status");
  t.appendChild(el("span", "toast-text", text));
  const close = () => { t.classList.add("out"); setTimeout(() => t.remove(), 220); };
  if (action) {
    const b = el("button", "", action.label);
    b.type = "button";
    b.addEventListener("click", () => { action.run(); close(); });
    t.appendChild(b);
  }
  const x = el("button", "", "Dismiss");
  x.type = "button";
  x.addEventListener("click", close);
  t.appendChild(x);
  box.appendChild(t);
  while (box.children.length > 4) box.firstChild.remove();
  setTimeout(close, kind === "error" ? 9000 : 5500);
}

/* ---- app state ------------------------------------------------------- */
const state = {
  schema: null,            // {algorithms, settings} from /api/schema
  runs: [], run: null, rows: [], since: 0,
  map: null, mapText: "",
  jobs: [],
  failures: 0, busy: false, drawnRun: null,
  autoSelect: null,        // a run we just started: select it as soon as it appears
};
const runByName = (n) => state.runs.find((r) => r.name === n);
const currentRun = () => runByName(state.run);

/* tracks are loaded once, on demand */
let tracksPromise = null;
function getTracks() {
  if (!tracksPromise) tracksPromise = api("GET", "/api/tracks").catch((e) => { tracksPromise = null; throw e; });
  return tracksPromise;
}
const TRACK_NAMES = { starter: "Starter Loop", aurora: "Aurora Ring" };
const trackName = (id) => TRACK_NAMES[String(id)] || "Track " + id;

/* ---- algorithms ------------------------------------------------------ */
function algoList() { return (state.schema && state.schema.algorithms) || []; }
function algoByKey(key) { return algoList().find((a) => a.key === key) || null; }

/* Which algorithm a run used. Older runs have no "algorithm" in their config: work it out from the switches. */
function algoOf(cfg) {
  cfg = cfg || {};
  if (cfg.algorithm && algoByKey(cfg.algorithm)) { const a = algoByKey(cfg.algorithm); return { key: a.key, name: a.name, about: a.about }; }
  if (cfg.algorithm) return { key: cfg.algorithm, name: cfg.algorithm, about: "" };
  const dq = !!cfg.double_dqn, du = !!cfg.dueling, n = Number(cfg.n_step || 1);
  if (cfg.double_dqn === undefined && cfg.n_step === undefined) return { key: null, name: "–", about: "" };
  for (const a of algoList()) {
    const s = a.switches;
    if (!!s.double_dqn === dq && !!s.dueling === du && s.n_step === n) return { key: a.key, name: a.name, about: a.about };
  }
  const parts = [du ? "Dueling" : null, dq ? "Double DQN" : "DQN", n > 1 ? n + "-step" : null].filter(Boolean);
  return { key: null, name: "Custom: " + parts.join(" + "), about: "A mix of switches that is not one of the presets." };
}
function trackLabelOf(run) {
  const st = (run && run.status) || {}, cfg = st.config || {};
  if (st.env === "tm") {
    const j = state.jobs.find((x) => x.kind === "train" && x.run === run.name);
    return j && j.track ? j.track : "Trackmania";
  }
  return cfg.track !== undefined ? trackName(cfg.track) : "–";
}
const envLabel = (env) => (env === "tm" ? "Trackmania" : "Simulator");

/* ---- looking at metric rows ------------------------------------------ */
function rolling(points, win) {
  const out = [];
  let sum = 0;
  for (let i = 0; i < points.length; i++) {
    sum += points[i].y;
    if (i >= win) sum -= points[i - win].y;
    out.push({ x: points[i].x, y: sum / Math.min(i + 1, win), row: points[i].row });
  }
  return out;
}
function metricPoints(rows, key, evalOnly) {
  const out = [];
  for (const r of rows) {
    if (evalOnly !== undefined && !!r.eval !== evalOnly) continue;
    if (isNum(r[key])) out.push({ x: r.episode, y: r[key], row: r });
  }
  return out;
}
/* Best time so far, and which finishes were records at the time they were set. */
function analyze(rows) {
  let best = Infinity, prevBest = null;
  const records = new Map();             // episode -> time it beat (or null for the first finish)
  for (const r of rows) {
    if (r.finished && isNum(r.race_time_s) && r.race_time_s < best) {
      const prev = isFinite(best) ? best : null;
      records.set(r.episode, prev);
      prevBest = prev;
      best = r.race_time_s;
    }
  }
  return { best: isFinite(best) ? best : null, prevBest, records };
}
/* timing-tower color of one finished row: purple = the run's best, green = a record when set */
function timeKind(row, an) {
  if (!row.finished || !isNum(row.race_time_s)) return "";
  if (an.best !== null && row.race_time_s === an.best) return "best";
  return an.records.has(row.episode) ? "up" : "";
}

/* ---- pages + router -------------------------------------------------- */
const PAGES = [
  ["control", "Control"], ["train", "New run"], ["runs", "All runs"], ["overview", "Charts"],
  ["trackmania", "Trackmania"], ["jobs", "Jobs"], ["tests", "Tests"],
];
const DEFAULT_PAGE = "control";
let currentPage = null;
function pageFromHash() {
  const n = location.hash.slice(1).split("?")[0];
  return PAGES.some((p) => p[0] === n) ? n : DEFAULT_PAGE;
}
function showPage(name, focus) {
  if (!PAGES.some((p) => p[0] === name)) name = DEFAULT_PAGE;
  const changed = name !== currentPage;
  currentPage = name;
  for (const [id] of PAGES) $("page-" + id).hidden = id !== name;
  for (const a of document.querySelectorAll(".navitem")) {
    if (a.dataset.page === name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
  document.title = PAGES.find((p) => p[0] === name)[1] + " · TrackBot Studio";
  if (focus) { const h = $("page-" + name).querySelector("h1"); if (h) h.focus({ preventScroll: true }); window.scrollTo(0, 0); }
  if (changed) Studio.emit("page", name);
  requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
}
function goto(name) {
  if (location.hash !== "#" + name) location.hash = "#" + name; else showPage(name, true);
}

/* ---- runs, rows, map: the polling loop -------------------------------- */
function selectRun(name) {
  state.run = name;
  state.rows = []; state.since = 0; state.map = null; state.mapText = ""; state.drawnRun = null;
  try { localStorage.setItem("trackbot.run", name); } catch (e) { /* storage may be blocked */ }
  const sel = $("runSelect"); if (sel.value !== name) sel.value = name;
  Studio.emit("run", name);
}

function renderRunSelect() {
  const sel = $("runSelect");
  const sig = state.runs.map((r) => r.name).join("|");
  if (sel.dataset.sig !== sig) {
    sel.replaceChildren();
    if (!state.runs.length) { const o = el("option", "", "No runs yet"); o.value = ""; sel.appendChild(o); }
    for (const r of state.runs) { const o = el("option", "", r.name); o.value = r.name; sel.appendChild(o); }
    sel.dataset.sig = sig;
  }
  if (state.run) sel.value = state.run;
}

/* One plain sentence about where a run stands. A live dot only when it really is training. */
function runStateText(r) {
  if (!r) return ["No runs yet", false];
  const st = r.status || {};
  const eps = isNum(st.episodes) ? fmtInt(st.episodes) + " attempts" : "";
  if (r.active) return [r.stop_requested ? "Stopping after this attempt" : "Training now" + (eps ? ", " + eps : ""), true];
  const age = secondsSince(st.updated);
  const names = { done: "Finished", stopped: "Stopped", error: "Stopped by an error" };
  if (names[st.state]) return [names[st.state] + (eps ? ", " + eps : ""), false];
  if (st.state === "training") return ["Last update " + fmtAgo(age), false];
  return [eps || "Waiting", false];
}
function renderSideState() {
  const [text, live] = runStateText(currentRun());
  setText($("runStateText"), text);
  $("runDot").className = "dot" + (live ? " live" : "");
  const srv = $("serverState");
  srv.textContent = state.failures >= 2 ? "Server not reachable. Is serve.py still running?" : "Server connected";
  srv.className = "server" + (state.failures >= 2 ? " off" : "");
  const running = state.jobs.filter((j) => j.status === "running").length;
  const nj = $("navJobs");
  nj.hidden = running === 0;
  if (running) { nj.replaceChildren(el("span", "dot live"), document.createTextNode(String(running))); nj.setAttribute("aria-label", running + " jobs running"); }
}

async function getJSON(url) {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) { const e = new Error("HTTP " + res.status); e.status = res.status; throw e; }
  return { data: await res.json(), res };
}

async function pollRuns() {
  if (state.busy) return;
  state.busy = true;
  try {
    const { data: runs } = await getJSON("/api/runs");
    state.failures = 0;
    state.runs = Array.isArray(runs) ? runs : [];
    if (state.autoSelect && runByName(state.autoSelect)) {
      if (state.run !== state.autoSelect) selectRun(state.autoSelect);
      state.autoSelect = null;
    }
    if (state.run && !runByName(state.run)) { state.run = null; }
    if (!state.run && state.runs.length) {
      let saved = null;
      try { saved = localStorage.getItem("trackbot.run"); } catch (e) { /* ignore */ }
      const live = state.runs.find((r) => r.active);
      selectRun(runByName(saved) ? saved : (live || state.runs[0]).name);
    }
    renderRunSelect();
    Studio.emit("runs", state.runs);
    if (!state.run) { renderSideState(); return; }

    const name = encodeURIComponent(state.run);
    const wasRun = state.run;
    const { data: rows, res } = await getJSON(`/api/run/${name}/metrics?since=${state.since}`);
    if (wasRun !== state.run) return;                       // user switched runs while we waited
    const next = parseInt(res.headers.get("X-Next-Since"), 10);
    let changed = state.drawnRun !== state.run;
    if (Number.isFinite(next) && next < state.since) { state.rows = []; state.since = 0; changed = true; }
    else if (Array.isArray(rows) && rows.length) {
      for (const r of rows) if (r && isNum(r.episode)) state.rows.push(r);
      state.since = Number.isFinite(next) ? next : state.since + rows.length;
      changed = true;
    }
    try {
      const mres = await fetch(`/api/run/${name}/map`, { cache: "no-store" });
      if (wasRun !== state.run) return;
      if (mres.ok) {
        const text = await mres.text();
        if (text !== state.mapText) { state.mapText = text; state.map = JSON.parse(text); Studio.emit("map", state.map); }
      } else if (state.mapText) { state.mapText = ""; state.map = null; Studio.emit("map", null); }
    } catch (e) { /* the map is optional */ }
    renderSideState();
    if (changed) { state.drawnRun = state.run; Studio.emit("rows", state.rows); }
    else Studio.emit("status", null);
  } catch (err) {
    state.failures++;
    renderSideState();
  } finally {
    state.busy = false;
  }
}

async function pollJobs() {
  try {
    state.jobs = await api("GET", "/api/jobs?tail=8");
    Studio.emit("jobs", state.jobs);
    renderSideState();
  } catch (e) { /* the run poll reports a missing server */ }
}

$("runSelect").addEventListener("change", (e) => { if (e.target.value) { selectRun(e.target.value); pollRuns(); } });

Studio.boot = async function () {
  showPage(pageFromHash(), false);
  window.addEventListener("hashchange", () => showPage(pageFromHash(), true));
  try { state.schema = await api("GET", "/api/schema"); Studio.emit("schema", state.schema); } catch (e) { toast(e.message, "error"); }
  pollRuns(); pollJobs();
  setInterval(() => { if (!document.hidden) { pollRuns(); pollJobs(); } }, POLL_MS);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) { pollRuns(); pollJobs(); } });
};
