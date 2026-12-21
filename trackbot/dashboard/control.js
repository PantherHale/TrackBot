/* TrackBot Studio: Control. The car on the track as it trains (live, ~10 updates a
   second), the run's key numbers, the buttons it is pressing, and stop / continue / exam. */
"use strict";

const Control = (() => {
  const LIVE_MS = 100, IDLE_MS = 2000, STALE_S = 4;
  const BUTTONS = ["Left + gas", "Gas", "Right + gas", "Left", "Coast", "Right",
                   "Left + gas + brake", "Gas + brake", "Right + gas + brake", "Left + brake", "Brake", "Right + brake"];
  const RAMP = [[91, 141, 239], [56, 189, 196], [143, 211, 106], [242, 193, 75], [240, 101, 63]];
  const rampColor = (t) => {
    t = Math.min(1, Math.max(0, t)) * (RAMP.length - 1);
    const i = Math.min(RAMP.length - 2, Math.floor(t)), u = t - i, a = RAMP[i], b = RAMP[i + 1];
    return `rgb(${[0, 1, 2].map((k) => Math.round(a[k] + (b[k] - a[k]) * u)).join(",")})`;
  };
  for (let i = 0; i < 12; i++) { const s = el("i"); s.style.background = rampColor(i / 11); $("ctRamp").appendChild(s); }

  const canvas = $("ctCanvas"), ctx = canvas.getContext("2d");
  const bg = document.createElement("canvas");
  let size = { w: 0, h: 0, dpr: 1 }, view = null, bgDirty = true;
  let track = [], roadWidth = null, closed = false, ghosts = [];
  let live = null, liveRun = null, isLive = false;
  let from = null, to = null, t0 = 0;              // smooth the car between updates
  let vmax = 60, visible = false, raf = 0, timer = 0, ui = {};
  let spsLast = null, sps = null;
  let mode = "live", rate = 2, swarm = null, swarmT = 0, lastFrame = 0, boardSig = "";
  const chart = new Chart($("chCtl"), { label: "Progress per attempt", yFormat: pctFmt, axisFormat: pctAxis, yMin: 0, yMax: 1.04, emptyText: "No attempts yet" });

  const put = (id, text) => { if (ui[id] !== text) { ui[id] = text; $(id).textContent = text; } };

  /* ---------- buttons panel, built once ---------- */
  // 6 rows for a classic brain, 12 for a technique brain: rebuilt when the button count changes
  let padRows = [];
  function buildPad(n) {
    $("ctPad").replaceChildren();
    padRows = BUTTONS.slice(0, n).map((name) => {
      const li = el("li"), bar = el("span", "padbar"), fill = el("i"), val = el("span", "padval mono", "–");
      bar.appendChild(fill);
      li.append(el("span", "padname", name), bar, val);
      $("ctPad").appendChild(li);
      return { li, fill, val };
    });
  }
  buildPad(6);

  /* ---------- map ---------- */
  // A real game map has no width in map.json: draw it as a Stadium road this wide (metres)
  const STADIUM_ROAD_M = 28, FOLLOW_PX_PER_M = 3.2;
  // lap-time goals per map, in seconds: the first one not yet beaten is shown under Best time
  const TARGETS = { A01: { goals: [23.90, 23.80], record: 23.65 } };
  let stadium = false, bestPath = [];
  function onMap(m) {
    track = m ? validPts(m.track) : [];
    roadWidth = m && isNum(m.width) && m.width > 0 ? m.width : null;
    stadium = track.length > 1 && roadWidth === null;
    if (stadium) roadWidth = STADIUM_ROAD_M;
    closed = !stadium && isClosedLine(track);
    ghosts = m && Array.isArray(m.paths) ? m.paths.slice(-3).map((p) => validPts(p.points)) : [];
    // the best saved lap: the fastest finish, else the one that got furthest
    const paths = m && Array.isArray(m.paths) ? m.paths : [];
    const fin = paths.filter((p) => p.finished && isNum(p.race_time_s));
    const pick = fin.length ? fin.reduce((a, b) => (b.race_time_s < a.race_time_s ? b : a))
                            : paths.reduce((a, b) => (!a || (b.progress || 0) > (a.progress || 0) ? b : a), null);
    bestPath = pick ? validPts(pick.points) : [];
    if (!swarm || !swarm.cars.length) swarm = buildSwarm();
    view = null; bgDirty = true;
  }
  function resize() {
    size = sizeCanvas(canvas);
    bg.width = canvas.width; bg.height = canvas.height;
    view = null; bgDirty = true;
  }
  function ensureView() {
    if (view || !size.w) return;
    const lists = [track];
    if (!track.length && live && live.trail) lists.push(live.trail);
    view = makeView(size.w, size.h, lists, roadWidth, 40);
  }
  function paintTrack(b, v) {
    if (track.length) {
      if (stadium) drawStadium(b, v, track, roadWidth, { marks: mode !== "follow" });
      else drawRoad(b, v, track, roadWidth, closed, { minRoad: 10 });
    }
    // the last few saved laps, faint, so you see where it usually goes
    b.lineJoin = "round"; b.lineCap = "round"; b.lineWidth = 1.5; b.strokeStyle = "rgba(237,237,237,0.10)";
    for (const g of ghosts) if (g.length > 1) { tracePath(b, v, g, false); b.stroke(); }
    // the best lap so far, in green
    if (bestPath.length > 1) {
      b.lineWidth = 2; b.strokeStyle = "rgba(76,195,138,0.6)"; b.setLineDash([2, 5]);
      tracePath(b, v, bestPath, false); b.stroke(); b.setLineDash([]);
    }
  }
  function buildBg() {
    ensureView();
    const b = bg.getContext("2d");
    b.setTransform(size.dpr, 0, 0, size.dpr, 0, 0);
    b.clearRect(0, 0, size.w, size.h);
    if (view) paintTrack(b, view);
    bgDirty = false;
  }

  /* ---------- drawing, every frame while visible ---------- */
  function draw(now) {
    if (!size.w) resize();
    // the car: slide from the last position to the new one over one update
    let pos = to;
    if (from && to && isLive) {
      const u = Math.max(0, Math.min(1, (now - t0) / LIVE_MS));   // frame and feed clocks can disagree a little
      pos = [from[0] + (to[0] - from[0]) * u, from[1] + (to[1] - from[1]) * u];
    }
    let v = view;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (mode === "follow" && pos) {       // close-up camera: redraw the road around the car each frame
      v = followView(size.w, size.h, pos, FOLLOW_PX_PER_M);
      ctx.setTransform(size.dpr, 0, 0, size.dpr, 0, 0);
      paintTrack(ctx, v);
    } else {
      if (bgDirty || !view) buildBg();
      v = view;
      ctx.drawImage(bg, 0, 0);
      ctx.setTransform(size.dpr, 0, 0, size.dpr, 0, 0);
    }
    if (!v || !live) return;

    const trail = Array.isArray(live.trail) ? live.trail : [];
    ctx.lineJoin = "round"; ctx.lineCap = "round"; ctx.lineWidth = mode === "follow" ? 4 : 3;
    ctx.globalAlpha = isLive ? 1 : 0.5;
    for (let i = 1; i < trail.length; i++) {
      const a = trail[i - 1], c = trail[i];
      ctx.strokeStyle = rampColor(((a[2] + c[2]) / 2) / vmax);
      ctx.beginPath(); ctx.moveTo(v.PX(a), v.PY(a)); ctx.lineTo(v.PX(c), v.PY(c)); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    if (!pos) return;
    let hx = 1, hy = 0;
    if (trail.length > 1) {
      const a = trail[Math.max(0, trail.length - 3)], c = trail[trail.length - 1];
      const d = Math.hypot(c[0] - a[0], c[1] - a[1]);
      if (d > 0.01) { hx = (c[0] - a[0]) / d; hy = (c[1] - a[1]) / d; }
    }
    const x = v.PX(pos), y = v.PY(pos);
    const ang = Math.atan2(-hy, hx);
    ctx.save(); ctx.translate(x, y); ctx.rotate(ang);
    if (mode === "follow") ctx.scale(1.4, 1.4);
    ctx.fillStyle = "rgba(229,165,75,0.18)"; ctx.beginPath(); ctx.arc(0, 0, 14, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = live.exam ? "#b98cf2" : "#e5a54b";
    ctx.strokeStyle = "#101011"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(9, 0); ctx.lineTo(-6, 5.5); ctx.lineTo(-3, 0); ctx.lineTo(-6, -5.5); ctx.closePath();
    ctx.fill(); ctx.stroke();
    ctx.restore();
  }
  function frame(ts) {
    raf = 0;
    if (!visible) return;
    if (mode === "swarm") drawSwarm(ts); else draw(ts);   // "live" and "follow" both draw the car
    lastFrame = ts;
    raf = requestAnimationFrame(frame);
  }
  function startLoop() { if (!raf && visible) raf = requestAnimationFrame(frame); }


  /* ---------- swarm: the last attempts all racing at once ---------- */
  function buildSwarm() {
    const src = (state.map && Array.isArray(state.map.paths)) ? state.map.paths : [];
    const cars = [];
    src.forEach((p, k) => {
      const pts = validPts(p.points);
      if (pts.length < 2) return;
      const dt = isNum(p.dt) && p.dt > 0 ? p.dt : 0.15;
      const cum = [0];
      for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
      cars.push({ pts, cum, dt, dur: (pts.length - 1) * dt, ep: p.episode, fin: !!p.finished, exam: !!p.eval,
                  time: p.race_time_s, age: src.length > 1 ? k / (src.length - 1) : 1 });
    });
    const longest = cars.reduce((m, c) => Math.max(m, c.dur), 0);
    return { cars, longest };
  }
  function carAt(c, t) {
    const f = Math.min(t, c.dur) / c.dt, i = Math.min(c.pts.length - 2, Math.floor(f)), u = Math.min(1, f - i);
    const a = c.pts[i], b = c.pts[i + 1];
    return { x: a[0] + (b[0] - a[0]) * u, y: a[1] + (b[1] - a[1]) * u, hx: b[0] - a[0], hy: b[1] - a[1],
             i, dist: c.cum[i] + (c.cum[i + 1] - c.cum[i]) * u, done: t >= c.dur };
  }
  function drawCar(x, y, hx, hy, color, scale) {
    const d = Math.hypot(hx, hy), ang = d > 1e-6 ? Math.atan2(-hy, hx) : 0;
    ctx.save(); ctx.translate(x, y); ctx.rotate(ang); ctx.scale(scale, scale);
    ctx.fillStyle = color; ctx.strokeStyle = "#101011"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(9, 0); ctx.lineTo(-6, 5.5); ctx.lineTo(-3, 0); ctx.lineTo(-6, -5.5); ctx.closePath();
    ctx.fill(); ctx.stroke(); ctx.restore();
  }
  function drawSwarm(now) {
    if (!size.w) resize();
    if (bgDirty || !view) buildBg();
    if (!swarm) swarm = buildSwarm();
    const dtS = lastFrame ? Math.min(0.1, (now - lastFrame) / 1000) : 0;
    swarmT += dtS * rate;
    if (swarmT > swarm.longest + 1.5) { swarm = buildSwarm(); swarmT = 0; }   // next heat, newest attempts
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(bg, 0, 0);
    ctx.setTransform(size.dpr, 0, 0, size.dpr, 0, 0);
    if (!view || !swarm.cars.length) { setBoard([]); return; }

    const states = swarm.cars.map((c) => ({ c, s: carAt(c, swarmT) }));
    // finished or crashed cars first (underneath), the running pack on top, newest last
    const colorOf = (c) => c.exam ? "#b98cf2" : c.fin ? "#4cc38a" : rampColor(0.15 + 0.85 * c.age);
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    for (const { c, s } of states) {
      const col = colorOf(c);
      // tail: the last ~1.5 s
      const back = Math.max(0, s.i - Math.round(1.5 / c.dt));
      ctx.globalAlpha = s.done ? 0.15 : 0.55; ctx.strokeStyle = col; ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = back; i <= s.i; i++) { const q = c.pts[i]; if (i === back) ctx.moveTo(view.PX(q), view.PY(q)); else ctx.lineTo(view.PX(q), view.PY(q)); }
      ctx.lineTo(view.PX([s.x, s.y]), view.PY([s.x, s.y])); ctx.stroke();
      ctx.globalAlpha = 1;
      const X = view.PX([s.x, s.y]), Y = view.PY([s.x, s.y]);
      if (s.done && !c.fin) {                       // crashed or ran out of time: a small cross where it ended
        ctx.strokeStyle = "rgba(239,106,110,0.7)"; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(X - 3.5, Y - 3.5); ctx.lineTo(X + 3.5, Y + 3.5); ctx.moveTo(X + 3.5, Y - 3.5); ctx.lineTo(X - 3.5, Y + 3.5); ctx.stroke();
      } else {
        ctx.globalAlpha = s.done ? 0.5 : 0.35 + 0.65 * c.age;
        drawCar(X, Y, s.hx, s.hy, col, 0.75);
        ctx.globalAlpha = 1;
      }
    }
    // the leader of the pack gets a ring and its attempt number
    const running = states.filter((o) => !o.s.done);
    const lead = (running.length ? running : states).reduce((a, b) => (b.s.dist > a.s.dist ? b : a));
    const LX = view.PX([lead.s.x, lead.s.y]), LY = view.PY([lead.s.x, lead.s.y]);
    ctx.strokeStyle = "#e5a54b"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(LX, LY, 11, 0, Math.PI * 2); ctx.stroke();
    ctx.font = CC.mono; ctx.fillStyle = "#ededed"; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText("#" + (lead.c.ep + 1), LX + 15, LY - 12);

    // standings: finishers by time, then everyone else by distance
    const order = states.slice().sort((a, b) => {
      const fa = a.c.fin && a.s.done, fb = b.c.fin && b.s.done;
      if (fa && fb) return a.c.time - b.c.time;
      if (fa !== fb) return fa ? -1 : 1;
      return b.s.dist - a.s.dist;
    });
    setBoard(order.slice(0, 6));
    put("ctSwarmInfo", `${swarm.cars.length} attempts · ${fmtTime(Math.min(swarmT, swarm.longest))}`);
  }
  function setBoard(rows) {
    const sig = rows.map((o) => o.c.ep + (o.c.fin && o.s.done ? "f" : Math.round(o.s.dist / 25))).join();
    if (sig === boardSig) return; boardSig = sig;
    const ol = $("ctBoard"); ol.replaceChildren();
    for (const o of rows) {
      const li = el("li");
      li.appendChild(el("span", "", "#" + (o.c.ep + 1) + (o.c.exam ? " exam" : "")));
      li.appendChild(o.c.fin && o.s.done ? el("span", "fin", fmtTime(o.c.time)) : el("span", "", Math.round(o.s.dist) + " m"));
      ol.appendChild(li);
    }
  }
  function setMode(m) {
    mode = m;
    for (const b of $("ctView").querySelectorAll(".segbtn")) b.setAttribute("aria-pressed", String(b.dataset.view === m));
    $("ctRate").hidden = m !== "swarm"; $("ctBoard").hidden = m !== "swarm";
    $("ctLegend").hidden = m === "swarm";
    put("ctSwarmInfo", "");
    bgDirty = true;                       // distance marks show only on the whole-track views
    if (m === "swarm") { swarm = buildSwarm(); swarmT = 0; boardSig = ""; }
  }
  $("ctView").addEventListener("click", (e) => { const b = e.target.closest(".segbtn"); if (b) setMode(b.dataset.view); });
  $("ctRate").addEventListener("click", (e) => {
    const b = e.target.closest(".segbtn"); if (!b) return;
    rate = Number(b.dataset.rate);
    for (const x of $("ctRate").querySelectorAll(".segbtn")) x.setAttribute("aria-pressed", String(x === b));
  });

  /* ---------- brain: inputs -> two layers of cells -> button scores ---------- */
  const bCanvas = $("ctBrain"), bctx = bCanvas.getContext("2d");
  const GROUPS = [["Speed", 0, 3], ["Turning", 3, 4], ["Angle to line", 4, 6], ["Off the line", 6, 7],
                  ["Road ahead", 7, 19], ["Wheels down", 19, 23], ["Gear", 23, 24], ["Last buttons", 24, 26]];
  function groupsFor(n) {              // 26 classic, 31 technique, +17 with 3D vision
    const tech = n === 31 || n === 48, o = tech ? 31 : 26;
    const g = GROUPS.concat(tech ? [["Brake held", 26, 27], ["Tyres sliding", 27, 31]] : []);
    if (n === o + 17) g.push(["Heights ahead", o, o + 6], ["Far road", o + 6, o + 15], ["Height, lap", o + 15, o + 17]);
    return g;
  }
  function nodeColor(v) {              // positive = amber, negative = blue, near zero = dark
    const a = Math.min(1, Math.abs(v));
    return v >= 0 ? `rgba(229,165,75,${0.12 + 0.88 * a})` : `rgba(106,169,238,${0.12 + 0.88 * a})`;
  }
  function drawBrain() {
    const sz = sizeCanvas(bCanvas), W = sz.w, H = sz.h;
    bctx.setTransform(sz.dpr, 0, 0, sz.dpr, 0, 0);
    bctx.clearRect(0, 0, W, H);
    const d = live;
    if (!d || !Array.isArray(d.obs)) {
      bctx.fillStyle = CC.text; bctx.font = CC.mono; bctx.textAlign = "center"; bctx.textBaseline = "middle";
      bctx.fillText("Waiting for the trainer", W / 2, H / 2); return;
    }
    const top = 12, bot = H - 12;
    const col = (n, x) => Array.from({ length: n }, (_, i) => [x, n === 1 ? (top + bot) / 2 : top + (bot - top) * i / (n - 1)]);
    const xs = [W * 0.2, W * 0.44, W * 0.64, W * 0.84];
    const L = [col(d.obs.length, xs[0]), col((d.h1 || []).length, xs[1]), col((d.h2 || []).length, xs[2]), col(d.q.length, xs[3])];
    const norm = (arr) => { const m = Math.max(1e-6, ...arr.map((v) => Math.abs(v || 0))); return arr.map((v) => (v || 0) / m); };
    const vals = [d.obs.map((v) => Math.max(-1, Math.min(1, v || 0))), norm(d.h1 || []), norm(d.h2 || []), null];
    const qs = d.q.filter(isNum), lo = Math.min(...qs), hi = Math.max(...qs);
    vals[3] = d.q.map((v) => (hi > lo ? (v - lo) / (hi - lo) : 0));

    // connections: each line is as bright as the cell it starts from is active
    bctx.lineWidth = 1;
    for (let l = 0; l < 3; l++) {
      for (let i = 0; i < L[l].length; i++) {
        const a = Math.abs(vals[l][i]); if (a < 0.08) continue;
        bctx.strokeStyle = vals[l][i] >= 0 ? `rgba(229,165,75,${0.03 + 0.14 * a})` : `rgba(106,169,238,${0.03 + 0.14 * a})`;
        bctx.beginPath();
        for (const t of L[l + 1]) { bctx.moveTo(L[l][i][0], L[l][i][1]); bctx.lineTo(t[0], t[1]); }
        bctx.stroke();
      }
    }
    // nodes
    for (let l = 0; l < 4; l++) {
      const r = l === 0 ? 3.5 : l === 3 ? 7 : 5;
      L[l].forEach(([x, y], i) => {
        bctx.beginPath(); bctx.arc(x, y, r, 0, Math.PI * 2);
        bctx.fillStyle = l === 3 ? (i === d.action ? "#e5a54b" : `rgba(237,237,237,${0.12 + 0.6 * vals[3][i]})`) : nodeColor(vals[l][i]);
        bctx.fill(); bctx.strokeStyle = "rgba(237,237,237,0.18)"; bctx.stroke();
      });
    }
    // labels
    bctx.font = CC.mono; bctx.textBaseline = "middle";
    bctx.textAlign = "right"; bctx.fillStyle = CC.text;
    for (const [name, a, b] of groupsFor(L[0].length)) {
      if (b > L[0].length) continue;
      const y0 = L[0][a][1], y1 = L[0][b - 1][1];
      bctx.fillText(name, xs[0] - 16, (y0 + y1) / 2);
      bctx.strokeStyle = "rgba(237,237,237,0.16)"; bctx.beginPath(); bctx.moveTo(xs[0] - 10, y0); bctx.lineTo(xs[0] - 10, y1); bctx.stroke();
    }
    bctx.textAlign = "left";
    L[3].forEach(([x, y], i) => {
      bctx.fillStyle = i === d.action ? "#ededed" : CC.text;
      bctx.fillText((BUTTONS[i] || "Button " + i) + (isNum(d.q[i]) ? "  " + d.q[i].toFixed(2) : ""), x + 14, y);
    });
    bctx.textAlign = "center"; bctx.fillStyle = CC.text;
  }

  /* ---------- the live feed ---------- */
  async function pollLive() {
    clearTimeout(timer);
    const r = currentRun();
    if (!visible || !r) { timer = setTimeout(pollLive, IDLE_MS); return; }
    const name = r.name;
    try {
      const res = await fetch(`/api/run/${encodeURIComponent(name)}/live`, { cache: "no-store" });
      if (name === state.run) {
        if (res.ok) onLive(await res.json(), name);
        else if (liveRun !== name) { live = null; liveRun = name; renderLive(); }
      }
    } catch (e) { /* server poll reports it */ }
    const fast = isLive || (currentRun() && currentRun().active);
    timer = setTimeout(pollLive, fast ? LIVE_MS : IDLE_MS);
  }
  function onLive(d, name) {
    const newLap = !live || liveRun !== name || d.episode !== live.episode;
    if (d.trail && d.trail.length) for (const p of d.trail) if (p[2] > vmax) vmax = p[2];
    const r = runByName(name);
    isLive = !!(r && r.active) && isNum(d.age_s) && d.age_s < STALE_S;
    from = newLap || !to ? [d.x, d.y] : (isLive ? currentPos() : [d.x, d.y]);
    to = [d.x, d.y]; t0 = performance.now();
    // steps per second, measured from the live feed
    if (spsLast && d.total_steps > spsLast.steps && d.t > spsLast.t) {
      const v = (d.total_steps - spsLast.steps) / (d.t - spsLast.t);
      sps = sps === null ? v : sps * 0.8 + v * 0.2;
    }
    if (!spsLast || d.t - spsLast.t > 1) spsLast = { steps: d.total_steps, t: d.t };
    if (liveRun !== name) { view = null; bgDirty = true; }
    live = d; liveRun = name;
    if (!track.length && view === null) bgDirty = true;
    renderLive();
  }
  function currentPos() {
    if (!from || !to) return to;
    const u = Math.max(0, Math.min(1, (performance.now() - t0) / LIVE_MS));
    return [from[0] + (to[0] - from[0]) * u, from[1] + (to[1] - from[1]) * u];
  }

  function renderLive() {
    const d = live, r = currentRun();
    $("ctEmpty").hidden = !!r;
    $("ctBadgeDot").className = "dot" + (isLive ? " live" : "");
    $("ctBadge").className = "badge" + (isLive ? " on" : "");
    if (!d) {
      put("ctBadgeText", r && r.active ? "Waiting for the trainer" : "Not training");
      put("ctAtt", "Attempt –"); put("ctMode", ""); put("ctClock", fmtTime(0));
      put("ctSpeed", "0"); put("ctProg", "0%"); put("ctRew", "0"); $("ctBar").style.width = "0%";
      put("ctPick", ""); for (const p of padRows) { p.li.className = ""; p.fill.style.width = "0%"; p.val.textContent = "–"; }
      return;
    }
    put("ctBadgeText", isLive ? "Live" : (r && r.active ? "Paused or loading" : "Last frame, not training"));
    put("ctAtt", "Attempt " + fmtInt(d.episode + 1));
    const ls = ((r && r.status && r.status.config) || {}).learn_start;
    put("ctMode", d.exam ? "Exam lap, no random buttons" : (isNum(ls) && d.memory < ls ? `Warming up ${fmtPct(d.memory / ls, 0)}, not learning yet` : "Practice lap, learning"));
    put("ctClock", fmtTime(d.race_time_s));
    put("ctSpeed", String(Math.round(d.speed_kmh)));
    put("ctProg", fmtPct(d.progress));
    put("ctRew", fmtNum(d.reward));
    $("ctBar").style.width = Math.max(0, Math.min(100, d.progress * 100)) + "%";
    $("ctBar").className = d.lap_over && d.finished ? "fin" : "";

    const q = Array.isArray(d.q) ? d.q : [];
    if (q.length && q.length !== padRows.length && q.length <= BUTTONS.length) buildPad(q.length);
    const qs = q.filter(isNum), lo = Math.min(...qs), hi = Math.max(...qs);
    const best = qs.length ? q.indexOf(hi) : -1;
    padRows.forEach((p, i) => {
      const v = q[i];
      p.li.className = (i === d.action ? "on" : "") + (i === best ? " best" : "");
      p.fill.style.width = isNum(v) && hi > lo ? (8 + 92 * (v - lo) / (hi - lo)) + "%" : "8%";
      p.val.textContent = isNum(v) ? v.toFixed(2) : "–";
    });
    put("ctPick", d.action === best ? "pressing its top choice" : "random button (exploring)");
    if (visible) drawBrain();
  }

  /* ---------- run numbers, attempts, curve ---------- */
  function renderRun() {
    const r = currentRun(), st = (r && r.status) || {}, rows = state.rows;
    const algo = algoOf(st.config);
    put("ctSub", r ? [r.name, envLabel(st.env || "sim"), trackLabelOf(r), algo.name].filter((x) => x && x !== "–").join(" · ") : "No run selected");

    const [txt, on] = runStateText(r);
    $("cStDot").className = "dot" + (on ? " live" : "");
    put("cSt", !r ? "–" : r.active ? (r.stop_requested ? "Stopping" : "Training") : ({ done: "Finished", stopped: "Stopped", error: "Error" }[st.state] || "Idle"));
    put("cStC", r ? (r.active ? txt.replace(/^Training now,?\s*/, "") || " " : (st.message || " ")) : " ");

    put("cEp", fmtInt(st.episodes));
    const last = rows[rows.length - 1];
    put("cEpC", last && isNum(last.wall_s) ? fmtDuration(last.wall_s) + " of training" : " ");
    put("cFin", fmtInt(st.finishes));
    const recent = rows.slice(-20), fin20 = recent.filter((x) => x.finished).length;
    put("cFinC", recent.length ? `${fin20} of the last ${recent.length}` : " ");
    // Best time = the best FULL lap (one go from the start); Go-Explore laps only in the caption
    const full = isNum(st.best_full_time_s) ? st.best_full_time_s : (isNum(st.best_time_s) && !("best_full_time_s" in st) ? st.best_time_s : null);
    put("cBest", isNum(full) ? fmtTime(full) : "–");
    const tgt = TARGETS[(trackLabelOf(r) || "").match(/A\d\d/) ? trackLabelOf(r).match(/A\d\d/)[0] : ""];
    if (tgt && st.env === "tm") {
      const goal = tgt.goals.find((g) => !(isNum(full) && full < g));
      const stitched = isNum(st.best_time_s) && isNum(full) && st.best_time_s < full ? " · restarts " + fmtTime(st.best_time_s) : "";
      put("cBestC", (goal ? "goal " + goal.toFixed(2) + " · " : "") + "record " + tgt.record.toFixed(2) + stitched);
    } else put("cBestC", st.best_progress ? "best progress " + fmtPct(st.best_progress) : " ");
    const eps = live && liveRun === state.run ? live.epsilon : (last ? last.epsilon : null);
    put("cEps", isNum(eps) ? fmtPct(eps, 1) : "–");
    const cfg = st.config || {};
    put("cEpsC", isNum(cfg.eps_end) ? "falls to " + fmtPct(cfg.eps_end, 0) : " ");
    let spsV = isLive && sps !== null ? sps : null;
    if (spsV === null && last && isNum(last.wall_s) && last.wall_s > 0) spsV = last.total_steps / last.wall_s;
    put("cSps", isNum(spsV) ? fmtInt(spsV) : "–");
    put("cSpsC", isLive ? "right now" : "average");

    // header buttons
    const isSim = (st.env || "sim") === "sim";
    const stopB = $("ctStop"), contB = $("ctContinue"), examB = $("ctExam");
    stopB.hidden = !(r && r.active);
    stopB.disabled = !!(r && r.stop_requested);
    contB.hidden = !r || !!r.active;
    contB.disabled = !(r && r.has_last);
    contB.title = r && !isSim ? "Continues in the real game: keep it open with the same map" : "";
    examB.disabled = !(r && r.has_best && isSim);
    examB.title = !r ? "" : !isSim ? "Exams run in the simulator" : !r.has_best ? "Needs a best brain, saved after the first exam lap" : "";

    renderThisRun();

    // live count in the nav
    const nLive = state.runs.filter((x) => x.active).length;
    const nl = $("navLive"); nl.hidden = nLive === 0;
    if (nLive) nl.replaceChildren(el("span", "dot live"), document.createTextNode(String(nLive)));
  }

  function renderFeed() {
    const ul = $("ctFeed"); ul.replaceChildren();
    const an = analyze(state.rows);
    const rows = state.rows.slice(-8).reverse();
    if (!rows.length) { ul.appendChild(el("li", "muted", "No attempts yet")); return; }
    for (const r of rows) {
      const li = el("li");
      li.appendChild(el("span", "mono fe-n", "#" + fmtInt(r.episode + 1)));
      const tag = el("span", "fe-tag", r.eval ? "exam" : ""); li.appendChild(tag);
      const bar = el("span", "bar fe-bar"), i = el("i"); i.style.width = Math.min(100, r.progress * 100) + "%"; if (r.finished) i.className = "fin"; bar.appendChild(i); li.appendChild(bar);
      if (r.finished) li.appendChild(timeFig(r.race_time_s, timeKind(r, an)));
      else li.appendChild(el("span", "mono muted", fmtPct(r.progress)));
      ul.appendChild(li);
    }
  }

  function renderCurve() {
    const rows = state.rows;
    const raw = metricPoints(rows, "progress", false);
    const exams = metricPoints(rows, "progress", true);
    chart.setSeries([
      { name: "Attempt", kind: "dots", color: CC.raw, alpha: 0.45, points: raw },
      { name: "Average of 20", kind: "line", color: CC.accent, width: 2, points: rolling(raw, AVG_WINDOW), tip: true },
      { name: "Exam", kind: "marks", color: CC.ink, points: exams, tip: true },
    ]);
  }

  function renderNow() {
    const ul = $("ctNow"); ul.replaceChildren();
    const running = state.jobs.filter((j) => j.status === "running");
    const activeRuns = state.runs.filter((r) => r.active && !running.some((j) => j.run === r.name));
    $("ctNowEmpty").hidden = running.length + activeRuns.length > 0;
    const mk = (label, fn, cls) => { const b = el("button", "btn small" + (cls ? " " + cls : ""), label); b.type = "button"; b.addEventListener("click", fn); return b; };
    for (const j of running) {
      const li = el("li");
      const txt = el("div", "nowtxt");
      txt.append(el("span", "l1", j.run ? `${j.kind === "train" ? "Training" : j.kind === "exam" ? "Exam" : j.label || j.kind} ${j.run}` : (j.label || j.kind)),
        el("span", "l2 mono", fmtDuration(j.elapsed_s) + " so far"));
      const acts = el("div", "nowacts");
      if (j.run && j.kind === "train" && j.run !== state.run) acts.appendChild(mk("Watch", () => { selectRun(j.run); pollRuns(); }));
      if (j.run && j.kind === "train" && j.run === state.run) acts.appendChild(el("span", "meta", "watching"));
      acts.appendChild(mk(j.stop_requested ? "Stopping" : "Stop", async () => {
        try { await api("POST", `/api/job/${j.id}/stop`, {}); toast("Stop requested.", "ok"); pollJobs(); } catch (e) { toast(e.message, "error"); }
      }));
      li.append(el("span", "dot live"), txt, acts); ul.appendChild(li);
    }
    for (const r of activeRuns) {   // started from TrackBot.bat or a terminal, not from here
      const li = el("li"), txt = el("div", "nowtxt");
      txt.append(el("span", "l1", "Training " + r.name), el("span", "l2 mono", "started outside this page"));
      const acts = el("div", "nowacts");
      if (r.name !== state.run) acts.appendChild(mk("Watch", () => { selectRun(r.name); pollRuns(); }));
      else acts.appendChild(el("span", "meta", "watching"));
      acts.appendChild(mk(r.stop_requested ? "Stopping" : "Stop", () => Runs.stop(r)));
      li.append(el("span", "dot live"), txt, acts); ul.appendChild(li);
    }
  }


  /* ---------- this run: setup, changed settings, brain files, notes ---------- */
  let notesFor = null, notesTimer = 0;
  function kvFill(dl, pairs) {
    dl.replaceChildren();
    for (const [k, v] of pairs) { dl.append(el("dt", "", k), el("dd", "mono", v)); }
    if (!pairs.length) dl.append(el("dt", "muted", "Nothing"), el("dd", "", ""));
  }
  function renderThisRun() {
    const r = currentRun(), st = (r && r.status) || {}, cfg = st.config || {};
    $("ctDup").disabled = !r;
    const canReplay = !!(r && r.best_run && r.best_run.env === "tm" && !r.active);
    for (const id of ["ctReplay", "ctFilm"]) {
      $(id).hidden = !(r && (r.status || {}).env === "tm");
      $(id).disabled = !canReplay;
      const b = $(id); if (!b.dataset.tip) b.dataset.tip = b.title;
      b.title = !r || !r.best_run ? "No best lap saved yet" : r.active ? "Stop the training first: the game serves one program at a time" : b.dataset.tip;
    } $("ctDel").disabled = !r || !!r.active;
    $("ctDel").title = r && r.active ? "Stop it first" : "";
    const last = state.rows[state.rows.length - 1];
    kvFill($("ctSetup"), r ? [
      ["Where", envLabel(st.env || "sim")], ["Track", trackLabelOf(r)], ["Algorithm", algoOf(cfg).name],
      ["Started", (st.started || "–").replace("T", " ")],
      ["Trained for", last && isNum(last.wall_s) ? fmtDuration(last.wall_s) : "–"],
      ["Started from", cfg.resume ? String(cfg.resume).split(/[\\/]/).slice(-2).join("/") + (cfg.brain_only ? " (skill only)" : "") : "scratch"],
    ] : []);
    const changed = [];
    const sw = (algoByKey(algoOf(cfg).key) || {}).switches || {};
    for (const s of ((state.schema && state.schema.settings) || [])) {
      if (s.key === "algorithm" || !(s.key in cfg)) continue;
      const base = s.key in sw ? sw[s.key] : s.default;
      if (cfg[s.key] !== base) changed.push([s.key, `${cfg[s.key]}  (default ${base})`]);
    }
    kvFill($("ctChanged"), changed);
    const cps = (r && r.checkpoints) || [];
    kvFill($("ctFiles"), r ? [
      ["Best brain", r.has_best ? "best.pt" : "not yet"],
      ["Latest brain", r.has_last ? "last.pt" : "not yet"],
      ["Best lap", r.best_run ? `attempt ${fmtInt(r.best_run.episode + 1)}, ` + (r.best_run.finished ? "finish " + fmtTime(r.best_run.race_time_s) : fmtPct(r.best_run.progress) + " of the track") : "not saved yet"],
      ["Videos", r.videos && r.videos.length ? `${r.videos.length} in runs\\${r.name}\\videos (copies in Videos\\TrackBot)` : "none yet"],
      ["Snapshots", cps.length ? `${cps.length}, newest at attempt ${fmtInt(cps[cps.length - 1].episode)}` : "none yet (every 100 attempts)"],
      ["Folder", r ? "runs\\" + r.name : "–"],
    ] : []);
    const ta = $("ctNotes");
    ta.disabled = !r;
    if (r && (notesFor !== r.name || document.activeElement !== ta)) {
      if (notesFor !== r.name || ta.value !== (r.notes || "")) { if (document.activeElement !== ta) ta.value = r.notes || ""; }
      notesFor = r.name;
    }
    if (!r) { ta.value = ""; notesFor = null; }
  }
  async function saveNotes() {
    const r = currentRun(); if (!r) return;
    const text = $("ctNotes").value;
    try { await api("POST", `/api/run/${encodeURIComponent(r.name)}/notes`, { text }); r.notes = text; put("ctNotesState", "Saved"); }
    catch (e) { put("ctNotesState", "Not saved: " + e.message); }
  }
  $("ctNotes").addEventListener("input", () => { put("ctNotesState", "Typing"); clearTimeout(notesTimer); notesTimer = setTimeout(saveNotes, 800); });
  $("ctNotes").addEventListener("blur", () => { if (notesTimer) { clearTimeout(notesTimer); notesTimer = 0; saveNotes(); } });
  async function replay(video) {
    const r = currentRun(); if (!r) return;
    try {
      await api("POST", `/api/run/${encodeURIComponent(r.name)}/replay`, { video, speed: 1 });
      toast(video ? "Filming the best lap: watch the game window. The MP4 lands in the run's videos folder." : "Playing the best lap in the game window.", "ok", { label: "See output", run: () => goto("jobs") });
      pollJobs();
    } catch (e) { toast(e.message, "error"); }
  }
  $("ctReplay").addEventListener("click", () => replay(false));
  $("ctFilm").addEventListener("click", () => replay(true));
  $("ctDup").addEventListener("click", () => { const r = currentRun(); if (r) Train.duplicate(r); });
  $("ctDel").addEventListener("click", () => { const r = currentRun(); if (r) Runs.doDelete(r); });

  /* ---------- header buttons ---------- */
  $("ctStop").addEventListener("click", () => { const r = currentRun(); if (r) Runs.stop(r); });
  $("ctContinue").addEventListener("click", () => { const r = currentRun(); if (r) Runs.doContinue(r); });
  $("ctExam").addEventListener("click", () => { const r = currentRun(); if (r) Runs.doExam(r); });

  /* ---------- follow a newly started run automatically ---------- */
  let wasActive = new Set();
  function followNew() {
    const now = new Set(state.runs.filter((r) => r.active).map((r) => r.name));
    const cur = currentRun();
    if (!(cur && cur.active)) {
      const fresh = [...now].find((n) => !wasActive.has(n));
      if (fresh && wasActive.size + now.size > 0 && fresh !== state.run) selectRun(fresh);
    }
    wasActive = now;
  }

  /* ---------- wiring ---------- */
  let started = false;
  Studio.on("map", onMap);
  Studio.on("run", () => { swarm = null; live = null; liveRun = null; isLive = false; from = to = null; sps = null; spsLast = null; vmax = 60; onMap(null); renderLive(); renderRun(); renderFeed(); renderCurve(); pollLive(); });
  Studio.on("rows", () => { renderRun(); renderFeed(); if (visible) renderCurve(); });
  Studio.on("status", () => renderRun());
  Studio.on("runs", () => {
    if (started) followNew();
    else {                       // first load: if something is training, show that
      const act = state.runs.filter((r) => r.active);
      wasActive = new Set(act.map((r) => r.name)); started = true;
      const cur = currentRun();
      if (act.length && !(cur && cur.active)) selectRun(act[0].name);
    }
    renderRun(); if (visible) renderNow();
  });
  Studio.on("jobs", () => { if (visible) renderNow(); });
  Studio.on("page", (n) => {
    visible = n === "control";
    if (visible) { resize(); renderRun(); renderFeed(); renderCurve(); renderNow(); renderLive(); startLoop(); pollLive(); }
  });
  window.addEventListener("resize", () => { if (visible) resize(); });
  const hashView = location.hash.match(/[?&]view=(swarm|follow)/);
  if (hashView) setMode(hashView[1]);
  renderLive();
  return {};
})();
