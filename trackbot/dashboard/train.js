/* TrackBot Studio: Train page. Environment, track, algorithm, run details and every setting. */
"use strict";

const Train = (() => {
  const NAME_RE = /^[A-Za-z0-9_.-]{1,60}$/;
  const f = { track: $("fTrack"), line: $("fLine"), port: $("fPort"), speed: $("fSpeed"), limit: $("fLimit"), name: $("fName"), minutes: $("fMinutes"), from: $("fFrom") };
  let env = "sim", algo = "double_dqn_nstep", tracks = [], nameTouched = false, busy = false;
  const overrides = {};          // setting key -> value (only when different from its baseline)
  const rows = {};               // setting key -> {row, input, def, reset, info}
  const badFields = new Set();

  const schemaSettings = () => ((state.schema && state.schema.settings) || []).filter((s) => s.key !== "algorithm");
  const trackById = (id) => tracks.find((t) => t.id === String(id));
  const lines = () => (TM.status && TM.status.lines.items) || [];

  /* ---------- environment ---------- */
  function setEnv(v) {
    env = v;
    for (const b of document.querySelectorAll("#envSeg .segbtn")) b.setAttribute("aria-checked", String(b.dataset.env === v));
    $("secSim").hidden = v !== "sim"; $("secTm").hidden = v !== "tm";
    setText($("envHint"), v === "sim" ? "The practice simulator runs on this laptop with no game open." : "Trains in the real game. It needs the game open with the plugin loaded: see the Trackmania page.");
    if (v === "tm") TM.refresh().then(fillLines);
    if (!nameTouched) f.name.value = suggestName();
    if (v === "sim") drawPreview();
    validate();
  }
  for (const b of document.querySelectorAll("#envSeg .segbtn")) b.addEventListener("click", () => setEnv(b.dataset.env));

  /* ---------- track (simulator) ---------- */
  function fillTracks() {
    const keep = f.track.value;
    f.track.replaceChildren();
    for (const t of tracks) { const o = el("option", "", t.id === "starter" ? "Starter Loop (simple, learns fast)" : t.id === "aurora" ? "Aurora Ring (F1-style circuit)" : `Track ${t.id} (random shape)`); o.value = t.id; f.track.appendChild(o); }
    f.track.value = trackById(keep) ? keep : "starter";
    onTrack();
  }
  function onTrack() {
    const t = trackById(f.track.value);
    setText($("trackInfo"), t ? `${t.name}, ${(t.length_m / 1000).toFixed(2)} km, ${t.closed ? "closed circuit" : "point to point"}, ${t.width_m} m wide` : " ");
    drawPreview();
    if (!nameTouched) f.name.value = suggestName();
    validate();
  }
  const pv = $("trackPreview");
  function drawPreview() {
    const t = trackById(f.track.value);
    const { w, h, dpr } = sizeCanvas(pv), c = pv.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h);
    if (!t || !w || !h) return;
    const view = makeView(w, h, [t.points], t.width_m, 16);
    if (view) drawRoad(c, view, t.points, t.width_m, t.closed, { minRoad: 6, noCentre: true });
  }
  new ResizeObserver(() => drawPreview()).observe(pv.parentElement);
  f.track.addEventListener("change", onTrack);

  /* ---------- Trackmania lines ---------- */
  function fillLines() {
    const keep = f.line.value;
    f.line.replaceChildren();
    const items = lines();
    if (!items.length) { const o = el("option", "", "No racing line recorded yet"); o.value = ""; f.line.appendChild(o); }
    for (const l of items) { const o = el("option", "", l.name + (l.length_m ? `  (${fmtInt(l.length_m)} m)` : "")); o.value = l.name; f.line.appendChild(o); }
    if (items.some((l) => l.name === keep)) f.line.value = keep;
    setText($("lineHint"), items.length ? "A racing line is the route you drove once. The bot measures its progress along it." : "Record one on the Trackmania page first. It takes one slow lap of the map.");
    if (!nameTouched) f.name.value = suggestName();
    validate();
  }
  f.line.addEventListener("change", () => { if (!nameTouched) f.name.value = suggestName(); validate(); });

  /* ---------- algorithm ---------- */
  function renderAlgos() {
    const box = $("algoList");
    box.replaceChildren();
    for (const a of algoList()) {
      const lab = el("label", "algo" + (a.key === algo ? " on" : ""));
      const inp = el("input"); inp.type = "radio"; inp.name = "algo"; inp.value = a.key; inp.checked = a.key === algo;
      inp.addEventListener("change", () => { algo = a.key; onAlgo(); });
      const body = el("span");
      const nm = el("b", "", a.name); const about = el("span", "about", a.about);
      const s = a.switches;
      const parts = s.iqn
        ? [s.brain === "simba" ? "SimBa" : null, "IQN", s.munchausen ? "Munchausen" : null, s.spr_weight ? "self-prediction" : null,
           s.techniques ? "brake + tyres" : null, s.reset_every ? "resets" : null,
           s.go_explore ? (s.ge_modes ? "Go-Explore by car state" : "Go-Explore") : null, `${s.n_step}-step`]
        : [`double ${s.double_dqn ? "on" : "off"}`, `dueling ${s.dueling ? "on" : "off"}`, `${s.n_step}-step`];
      const sw = el("span", "sw-line", parts.filter(Boolean).join(" · "));
      body.append(nm, about, sw);
      const hb = helpButton(s.iqn
        ? `${a.name}: ${a.about} IQN learns the range of outcomes per button; Munchausen adds the brain's own opinion to each reward; resets wipe the last layers now and then; Go-Explore starts some practice runs from saved points. Start it from an older brain to warm-start it.`
        : `${a.name}: ${a.about} It is made of three switches: double DQN (two opinions, less over-optimism), dueling head (value plus advantage) and n-step (how many real rewards are added up first).`);
      lab.append(inp, body, hb);
      box.appendChild(lab);
    }
  }
  function baseline(info) {
    const sw = (algoByKey(algo) || {}).switches || {};
    return info.key in sw ? sw[info.key] : info.default;
  }
  function onAlgo() {
    for (const k of ["double_dqn", "dueling", "n_step"]) delete overrides[k];
    for (const l of document.querySelectorAll("#algoList .algo")) l.classList.toggle("on", l.querySelector("input").checked);
    for (const k in rows) syncRow(k);
    if (!nameTouched) f.name.value = suggestName();
    updateCounts(); validate();
  }

  /* ---------- settings editor ---------- */
  function buildSettings() {
    const host = $("setGroups");
    host.replaceChildren();
    for (const k in rows) delete rows[k];
    const groups = [];
    for (const s of schemaSettings()) {
      let g = groups.find((x) => x.name === s.group);
      if (!g) { g = { name: s.group, items: [] }; groups.push(g); }
      g.items.push(s);
    }
    for (const g of groups) {
      const d = el("details", "group"); d.dataset.group = g.name;
      const sum = el("summary"); sum.append(el("span", "", g.name), el("span", "cnt", `${g.items.length} settings`), svgIcon("chevron"));
      d.appendChild(sum);
      for (const s of g.items) d.appendChild(buildRow(s));
      host.appendChild(d);
    }
    updateCounts();
  }
  function buildRow(info) {
    const row = el("div", "setrow" + (info.locked ? " locked" : ""));
    const left = el("div");
    const nm = el("span", "nm", info.about || info.key);
    nm.appendChild(helpButton(`${info.about || info.key} Technical name: ${info.key}. Standard value: ${info.default}.${info.locked ? " Fixed: changing it would break the shape of the brain." : ""}`));
    left.append(nm, el("span", "ab", info.key));
    let input;
    if (info.type === "bool") {
      input = el("input"); input.type = "checkbox";
      const wrap = el("label", "bool"); wrap.append(input, el("span", "", "On"));
      input.addEventListener("change", () => { setText(wrap.lastChild, input.checked ? "On" : "Off"); change(info, input.checked); });
      row.append(left, wrap);
    } else {
      input = el("input", "input mono");
      input.type = info.type === "str" ? "text" : "number";
      if (info.type === "int") { input.step = "1"; input.inputMode = "numeric"; } else if (info.type === "float") { input.step = "any"; input.inputMode = "decimal"; }
      input.addEventListener("input", () => change(info, input.value));
      row.append(left, input);
    }
    input.setAttribute("aria-label", info.about || info.key);
    const def = el("div", "def");
    const defTxt = el("span", "", "");
    const reset = el("button", "iconbtn reset"); reset.type = "button"; reset.append(svgIcon("reset")); reset.setAttribute("aria-label", "Reset " + info.key + " to default"); reset.hidden = true;
    reset.addEventListener("click", () => { delete overrides[info.key]; badFields.delete(info.key); syncRow(info.key); updateCounts(); validate(); });
    def.append(defTxt, reset);
    if (info.locked) { input.disabled = true; defTxt.textContent = ""; def.prepend(svgIcon("lock")); def.appendChild(el("span", "", "fixed")); }
    row.appendChild(def);
    rows[info.key] = { row, input, defTxt, reset, info };
    syncRow(info.key);
    return row;
  }
  function parse(info, raw) {
    if (info.type === "bool") return !!raw;
    if (info.type === "str") return String(raw).trim();
    if (raw === "" || raw === null) return NaN;
    const n = Number(raw);
    if (!Number.isFinite(n)) return NaN;
    if (info.type === "int" && !Number.isInteger(n)) return NaN;
    return n;
  }
  function change(info, raw) {
    const v = parse(info, raw);
    const r = rows[info.key];
    if (typeof v === "number" && Number.isNaN(v)) { badFields.add(info.key); r.input.setAttribute("aria-invalid", "true"); }
    else {
      badFields.delete(info.key); r.input.removeAttribute("aria-invalid");
      if (v === baseline(info)) delete overrides[info.key]; else overrides[info.key] = v;
    }
    syncRow(info.key, true); updateCounts(); validate();
  }
  function syncRow(key, fromInput) {
    const r = rows[key]; if (!r) return;
    const base = baseline(r.info);
    const val = key in overrides ? overrides[key] : base;
    if (!fromInput) {
      if (r.info.type === "bool") { r.input.checked = !!val; setText(r.input.parentElement.lastChild, val ? "On" : "Off"); }
      else r.input.value = String(val);
      r.input.removeAttribute("aria-invalid");
    }
    const changed = key in overrides;
    r.row.classList.toggle("changed", changed);
    r.reset.hidden = !changed;
    if (!r.info.locked) r.defTxt.textContent = "default " + (r.info.type === "bool" ? (base ? "on" : "off") : String(base));
  }
  function updateCounts() {
    let total = 0;
    for (const d of document.querySelectorAll("#setGroups .group")) {
      const keys = [...d.querySelectorAll(".setrow.changed")].length;
      total += keys;
      const c = d.querySelector(".cnt");
      c.textContent = keys ? `${keys} changed` : `${d.querySelectorAll(".setrow").length} settings`;
      c.classList.toggle("on", keys > 0);
    }
    setText($("setCount"), total ? `${total} changed from default` : "all at default");
  }

  /* ---------- run details ---------- */
  function suggestName() {
    const base = env === "tm" ? "tm_" + (f.line.value || "line").replace(/\.npy$/, "") : isNaN(Number(f.track.value)) ? f.track.value : "track" + (f.track.value || "0");
    const taken = new Set(state.runs.map((r) => r.name));
    for (let i = 1; i < 500; i++) { const n = `${base}_try${i}`; if (!taken.has(n)) return n; }
    return base + "_" + Date.now().toString(36);
  }
  function fillFrom() {
    const sig = state.runs.filter((r) => r.has_best).map((r) => r.name).join("|");
    if (f.from.dataset.sig === sig) return;
    f.from.dataset.sig = sig;
    const keep = f.from.value;
    f.from.replaceChildren();
    const none = el("option", "", "None, learn from scratch"); none.value = ""; f.from.appendChild(none);
    for (const r of state.runs.filter((x) => x.has_best)) {
      const bp = r.status && isNum(r.status.best_progress) ? `  (best ${fmtPct(r.status.best_progress, 0)})` : "";
      const o = el("option", "", r.name + bp); o.value = r.name; f.from.appendChild(o);
    }
    f.from.value = state.runs.some((r) => r.name === keep && r.has_best) ? keep : "";
  }

  function values() {
    return { env, track: f.track.value, line: f.line.value, port: f.port.value.trim(), speed: f.speed.value.trim(), limit: f.limit.value.trim(), name: f.name.value.trim(), minutes: f.minutes.value.trim(), from: f.from.value };
  }
  function problem(v) {
    const m = Number(v.minutes);
    if (v.minutes === "" || !Number.isInteger(m) || m < 1 || m > 600) return ["minutes", "Minutes must be a whole number from 1 to 600."];
    if (!NAME_RE.test(v.name) || /^\.+$/.test(v.name)) return ["name", v.name ? "Use 1 to 60 letters, digits, _ . or - and no spaces." : "Give this run a name."];
    if (runByName(v.name)) return ["name", "A run with this name already exists. Pick a new name, or use Continue on it."];
    if (env === "sim" && !trackById(v.track)) return ["track", "Pick a track."];
    if (env === "tm") {
      if (!v.line) return ["line", "Pick a racing line first."];
      const p = Number(v.port), sp = Number(v.speed), lim = Number(v.limit);
      if (!Number.isInteger(p) || p < 1024 || p > 65535) return ["port", "Game port must be a whole number from 1024 to 65535."];
      if (!(sp >= 0.5 && sp <= 20)) return ["speed", "Game speed must be between 0.5 and 20."];
      if (!(lim >= 5 && lim <= 600)) return ["limit", "Time limit must be between 5 and 600 seconds."];
    }
    if (badFields.size) return ["settings", "Fix the highlighted setting: " + [...badFields][0]];
    return null;
  }
  const q = (s) => (/\s/.test(s) ? `"${s}"` : s);
  function commandText(v) {
    const parts = ["python trackbot\\train.py", "--env " + env];
    if (env === "sim") parts.push("--track " + (v.track || "?"));
    else parts.push("--line trackbot\\lines\\" + (v.line || "?"), "--port " + (v.port || "?"), "--game-speed " + (v.speed || "?"), "--time-limit " + (v.limit || "?"));
    parts.push("--minutes " + (v.minutes || "?"), "--run-name " + q(v.name || "?"), "--algo " + algo);
    for (const [k, val] of Object.entries(overrides)) parts.push(`--set ${k}=${typeof val === "boolean" ? String(val) : val}`);
    if (v.from) parts.push(`--resume runs\\${v.from}\\best.pt --brain-only`);
    return parts.join(" \\\n  ");
  }
  function validate() {
    const v = values();
    const p = problem(v);
    $("fMinutesErr").textContent = p && p[0] === "minutes" ? p[1] : "";
    $("fNameErr").textContent = p && p[0] === "name" ? p[1] : "";
    f.minutes.setAttribute("aria-invalid", String(!!(p && p[0] === "minutes")));
    f.name.setAttribute("aria-invalid", String(!!(p && p[0] === "name")));
    $("btnStart").disabled = !!p || busy;
    setText($("startHint"), p && !["minutes", "name"].includes(p[0]) ? p[1] : " ");
    $("cmdPreview").textContent = commandText(v);
    const sum = $("sumList"); sum.replaceChildren();
    const add = (k, val) => sum.append(el("dt", "", k), el("dd", "", val));
    add("Environment", envLabel(env));
    add(env === "sim" ? "Track" : "Racing line", env === "sim" ? (trackById(v.track) ? trackById(v.track).name : "–") : (v.line || "–"));
    add("Algorithm", (algoByKey(algo) || { name: algo }).name);
    add("Length", v.minutes ? v.minutes + " min" : "–");
    add("Run name", v.name || "–");
    add("Brain", v.from ? "from " + v.from : "from scratch");
    add("Settings", Object.keys(overrides).length ? Object.keys(overrides).length + " changed" : "all default");
    return !p;
  }
  for (const el_ of [f.port, f.speed, f.limit, f.minutes]) el_.addEventListener("input", validate);
  f.name.addEventListener("input", () => { nameTouched = true; validate(); });
  f.from.addEventListener("change", validate);
  for (const b of document.querySelectorAll("#minuteChips .chip")) b.addEventListener("click", () => { f.minutes.value = b.dataset.min; validate(); });

  /* ---------- submit ---------- */
  $("trainForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (busy || !validate()) return;
    const v = values();
    const body = { env, minutes: Number(v.minutes), run_name: v.name, algo, settings: { ...overrides } };
    if (env === "sim") body.track = v.track;
    else Object.assign(body, { line: v.line, port: Number(v.port), game_speed: Number(v.speed), time_limit: Number(v.limit) });
    if (v.from) body.from_run = v.from;
    busy = true; $("btnStart").disabled = true; setText($("btnStart"), "Starting");
    try {
      const res = await api("POST", "/api/train", body);
      state.autoSelect = v.name;
      toast(`Training "${v.name}" started.`, "ok", { label: "Watch it", run: () => goto("control") });
      if (res.warning) toast(res.warning, "warn");
      nameTouched = false; f.name.value = suggestName();
      pollJobs(); pollRuns();
    } catch (err) { toast(err.message, "error"); }
    finally { busy = false; setText($("btnStart"), "Start training"); validate(); }
  });

  /* ---------- outside entry points ---------- */
  /* "Duplicate settings": the same environment, track, algorithm and settings as an old run */
  function duplicate(r) {
    const st = (r && r.status) || {}, cfg = st.config || {};
    setEnv(st.env === "tm" ? "tm" : "sim");
    if (cfg.track !== undefined && trackById(cfg.track)) { f.track.value = String(cfg.track); onTrack(); }
    const a = algoOf(cfg);
    if (a.key && algoByKey(a.key)) { algo = a.key; renderAlgos(); onAlgo(); }
    for (const k in overrides) delete overrides[k];
    for (const s of schemaSettings()) {
      if (s.locked || !(s.key in cfg)) continue;
      if (cfg[s.key] !== baseline(s)) overrides[s.key] = cfg[s.key];
    }
    for (const k in rows) syncRow(k);
    updateCounts();
    nameTouched = false; f.name.value = suggestName(); validate();
    goto("train");
    toast(`Settings copied from "${r.name}". Change anything, then press Start training.`, "ok");
  }

  function prefill(opts) {
    if (opts.env) setEnv(opts.env);
    if (opts.line) { TM.refresh().then(() => { fillLines(); f.line.value = opts.line; if (!nameTouched) f.name.value = suggestName(); validate(); }); }
    validate();
  }

  Studio.on("schema", () => { renderAlgos(); buildSettings(); validate(); });
  Studio.on("runs", () => { fillFrom(); if (!f.name.value) f.name.value = suggestName(); validate(); });
  Studio.on("page", (n) => { if (n === "train") { drawPreview(); if (env === "tm") TM.refresh().then(fillLines); } });
  getTracks().then((t) => { tracks = t; fillTracks(); }).catch(() => setText($("trackInfo"), "Could not load the track list."));
  validate();
  return { prefill, setEnv, duplicate };
})();
