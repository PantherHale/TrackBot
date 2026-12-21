/* TrackBot Studio: "Start a run" card on Control, and the run's videos (play, download,
   open the share folder). */
"use strict";

const Quick = (() => {
  const where = $("qkWhere"), from = $("qkFrom"), mins = $("qkMin"), nameIn = $("qkName"), go = $("qkGo");
  let nameTouched = false, linesSig = "", fromSig = "", busy = false;
  const SIM = [["sim:starter", "Simulator · Starter Loop"], ["sim:aurora", "Simulator · Aurora Ring"]];

  /* ---------- the "where" list: recorded Trackmania lines first, then the simulator ---------- */
  async function fillWhere() {
    let lines = [];
    try { lines = ((await api("GET", "/api/tm/status")).lines || {}).items || []; } catch (e) { /* game page not ready */ }
    const sig = lines.map((l) => l.name).join("|");
    if (sig === linesSig && where.options.length) return;
    linesSig = sig;
    const keep = where.value;
    where.replaceChildren();
    for (const l of lines) {
      const o = el("option", "", "Trackmania · " + l.name.replace(/\.npy$/, "") + (l.length_m ? `  (${fmtInt(l.length_m)} m)` : ""));
      o.value = "tm:" + l.name; where.appendChild(o);
    }
    for (const [v, label] of SIM) { const o = el("option", "", label); o.value = v; where.appendChild(o); }
    if ([...where.options].some((o) => o.value === keep)) where.value = keep;
    fromSig = ""; fillFrom(); suggest(); hint();
  }

  /* ---------- "start from": scratch, or the best brain of an earlier run ---------- */
  function fillFrom() {
    const withBrain = state.runs.filter((r) => r.has_best);
    const sig = withBrain.map((r) => r.name).join("|");
    if (sig === fromSig) return;
    fromSig = sig;
    const keep = from.value;
    from.replaceChildren();
    const s = el("option", "", "Scratch (a new brain)"); s.value = ""; from.appendChild(s);
    for (const r of withBrain) {
      const best = r.status && r.status.best_time_s;
      const o = el("option", "", r.name + (isNum(best) ? `  (best ${fmtTime(best)})` : ""));
      o.value = r.name; from.appendChild(o);
    }
    if ([...from.options].some((o) => o.value === keep)) from.value = keep;
    else {                              // default: the best brain trained on the same place
      const tm = where.value.startsWith("tm:");
      const same = (r) => !!r && !!r.has_best && ((r.status || {}).env === "tm") === tm;
      const cur = currentRun();
      const pick = same(cur) ? cur : withBrain.find(same);
      from.value = pick ? pick.name : "";
    }
  }

  function suggest() {
    if (nameTouched) return;
    const place = (where.value.split(":")[1] || "run").replace(/\.npy$/, "");
    const d = new Date(), p = (n) => String(n).padStart(2, "0");
    nameIn.value = `${place}_${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}`;
  }

  function hint() {
    const tm = where.value.startsWith("tm:");
    const gameBusy = state.runs.some((r) => r.active && (r.status || {}).env === "tm");
    setText($("qkHint"), tm && gameBusy ? "The game is busy with a training: stop it first, or pick the simulator"
      : tm ? "Plays in the Trackmania window at 4x speed. Keep the game open on this map" : "Runs in the built-in simulator, no game needed");
    go.disabled = busy || (tm && gameBusy);
  }

  async function start(e) {
    e.preventDefault();
    const [kind, place] = where.value.split(":");
    const minutes = Number(mins.value);
    if (!Number.isInteger(minutes) || minutes < 1 || minutes > 600) { toast("Minutes: a whole number from 1 to 600", "error"); return; }
    const name = nameIn.value.trim();
    if (!/^[A-Za-z0-9_.-]{1,60}$/.test(name)) { toast("Name: letters, digits, _ . - only", "error"); return; }
    const body = { env: kind, minutes, run_name: name };
    if (kind === "tm") Object.assign(body, { line: place, port: 8478, game_speed: 1.3, time_limit: 40 });
    else body.track = place;
    if (from.value) body.from_run = from.value;
    busy = true; hint(); setText(go, "Starting");
    try {
      const res = await api("POST", "/api/train", body);
      state.autoSelect = name;
      toast(`"${name}" started.`, "ok");
      if (res.warning) toast(res.warning, "warn");
      nameTouched = false; suggest();
    } catch (err) { toast(err.message, "error"); }
    finally {
      busy = false; hint();
      go.replaceChildren(); go.insertAdjacentHTML("afterbegin", '<svg class="ic" aria-hidden="true"><use href="#i-play"/></svg>'); go.append("Start");
    }
  }

  where.addEventListener("change", () => { fromSig = ""; fillFrom(); suggest(); hint(); });
  nameIn.addEventListener("input", () => { nameTouched = true; });
  $("qkForm").addEventListener("submit", start);

  /* ---------- videos of the selected run ---------- */
  const box = $("ctVideos"), pick = $("ctVidPick"), vid = $("ctVid"), dl = $("ctVidDl");
  let vidSig = "";
  const vidUrl = (run, file) => `/api/run/${encodeURIComponent(run)}/video/${encodeURIComponent(file)}`;
  function renderVideos() {
    const r = currentRun(), list = (r && r.videos) || [];
    box.hidden = !list.length;
    const sig = (r ? r.name : "") + "|" + list.join("|");
    if (sig === vidSig) return;
    vidSig = sig;
    pick.replaceChildren();
    for (const f of [...list].reverse()) {           // newest first
      const m = f.match(/(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})/);
      const o = el("option", "", m ? `${m[3]}/${m[2]} ${m[4]}:${m[5]}  ·  ${f}` : f);
      o.value = f; pick.appendChild(o);
    }
    if (list.length) show(r.name, pick.value);
    else { vid.removeAttribute("src"); vid.load(); }
  }
  function show(run, file) {
    vid.src = vidUrl(run, file);
    dl.href = vid.src;
    dl.setAttribute("download", `TrackBot_${run}_${file}`);
  }
  pick.addEventListener("change", () => { const r = currentRun(); if (r) show(r.name, pick.value); });
  $("ctVidFolder").addEventListener("click", async () => {
    try { const res = await api("POST", "/api/videos/open", {}); toast("Opened " + res.folder, "ok"); }
    catch (e) { toast(e.message, "error"); }
  });

  Studio.on("runs", () => { fillFrom(); hint(); renderVideos(); });
  Studio.on("run", () => renderVideos());
  Studio.on("page", (n) => { if (n === "control") fillWhere(); });
  fillWhere();
  return { refresh: fillWhere };
})();
