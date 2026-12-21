/* TrackBot Studio charts: one small canvas chart class and the shared map drawing helpers.
   Chart colors: raw values stay in quiet neutrals, the thing you track gets the accent. */
"use strict";

const CC = {
  text: "#85858b", text2: "#a1a1a6", ink: "#ededed",
  grid: "rgba(237,237,237,0.07)", axis: "rgba(237,237,237,0.16)",
  accent: "#e5a54b", raw: "#7b7b82", card: "#19191b",
  mono: '11px "Cascadia Mono", Consolas, ui-monospace, monospace',
};
/* One hue per run, only used when several runs share a chart. The accent leads. */
const RUN_HUES = ["#e5a54b", "#6aa9ee", "#4fc4b0", "#d98bb4"];

/* ---- axis helpers ---- */
function niceTicks(lo, hi, count) {
  if (!(hi > lo)) hi = lo + 1;
  const raw = (hi - lo) / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}
function axisNum(v) {
  const a = Math.abs(v);
  if (a >= 1e6) return +(v / 1e6).toFixed(2) + "M";
  if (a >= 1e4) return +(v / 1e3).toFixed(1) + "k";
  if (a >= 100) return String(Math.round(v));
  if (a >= 1) return String(+v.toFixed(2));
  return String(+v.toPrecision(2));
}
const pctFmt = (v) => (v * 100).toFixed(1) + "%";
const pctAxis = (v) => Math.round(v * 100) + "%";
function percentile(sorted, p) {
  if (!sorted.length) return 0;
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(p * (sorted.length - 1))))];
}

/* ---- tooltip ---- */
const tipEl = $("tip");
function showTip(cx, cy, title, lines) {
  tipEl.replaceChildren(el("b", "", title));
  for (const l of lines) {
    const row = el("div"), left = el("span"), sw = el("i");
    sw.style.background = l.color;
    left.append(sw, document.createTextNode(l.label));
    row.append(left, el("em", "", l.value));
    tipEl.appendChild(row);
  }
  tipEl.hidden = false;
  const r = tipEl.getBoundingClientRect();
  let x = cx + 16, y = cy + 14;
  if (x + r.width > window.innerWidth - 8) x = cx - r.width - 16;
  if (y + r.height > window.innerHeight - 8) y = cy - r.height - 14;
  tipEl.style.left = Math.max(8, x) + "px"; tipEl.style.top = Math.max(8, y) + "px";
}
const hideTip = () => { tipEl.hidden = true; };

/* ---- legend ---- */
function buildLegend(ul, items) {
  ul.replaceChildren();
  for (const it of items) {
    const li = el("li"), sw = el("i", "sw " + (it.cls || ""));
    sw.style.background = it.color;
    if (it.cls === "ring") sw.style.borderColor = it.color;
    li.append(sw, document.createTextNode(it.text));
    ul.appendChild(li);
  }
}

/* ---- the chart ----
   series: [{name, kind: "line"|"dots"|"marks", color, width, alpha, radius, points: [{x, y}], tip: true}] */
class Chart {
  constructor(host, opts) {
    this.host = host; this.opts = opts;
    this.canvas = document.createElement("canvas");
    this.canvas.setAttribute("role", "img");
    this.canvas.setAttribute("aria-label", opts.label);
    host.appendChild(this.canvas);
    this.ctx = this.canvas.getContext("2d");
    this.series = []; this.hoverX = null;
    this.pad = Object.assign({ l: 48, r: 12, t: 8, b: 24 }, opts.pad || {});
    this.size();
    new ResizeObserver(() => { this.size(); this.draw(); }).observe(host);
    this.canvas.addEventListener("mousemove", (e) => this.onMove(e));
    this.canvas.addEventListener("mouseleave", () => { this.hoverX = null; hideTip(); this.draw(); });
  }
  size() {
    const dpr = window.devicePixelRatio || 1;
    this.w = this.host.clientWidth; this.h = this.host.clientHeight; this.dpr = dpr;
    this.canvas.width = Math.max(1, Math.round(this.w * dpr));
    this.canvas.height = Math.max(1, Math.round(this.h * dpr));
  }
  setSeries(series, summary) {
    this.series = series;
    if (summary) this.canvas.setAttribute("aria-label", this.opts.label + ". " + summary);
    this.ranges(); this.draw();
  }
  ranges() {
    const o = this.opts;
    let x0 = Infinity, x1 = -Infinity; const ys = [];
    for (const s of this.series) for (const p of s.points) {
      if (p.x < x0) x0 = p.x; if (p.x > x1) x1 = p.x; ys.push(p.y);
    }
    this.empty = !ys.length;
    if (this.empty) return;
    if (x1 === x0) x1 = x0 + 1;
    this.x0 = x0; this.x1 = x1;
    ys.sort((a, b) => a - b);
    let lo = ys[0], hi = ys[ys.length - 1];
    if (o.robust && ys.length > 20) { lo = percentile(ys, 0.01); hi = percentile(ys, 0.985); }
    if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
    const padY = (hi - lo) * 0.08; lo -= padY; hi += padY;
    if (o.yMin !== undefined) lo = o.yMin;
    if (o.yMax !== undefined) hi = o.yMax;
    this.y0 = lo; this.y1 = hi;
  }
  X(v) { return this.pad.l + (v - this.x0) / (this.x1 - this.x0) * (this.w - this.pad.l - this.pad.r); }
  Y(v) { return this.pad.t + (1 - (v - this.y0) / (this.y1 - this.y0)) * (this.h - this.pad.t - this.pad.b); }

  nearest(s, xv) {
    const pts = s.points; if (!pts.length) return null;
    let a = 0, b = pts.length - 1;
    while (b - a > 1) { const m = (a + b) >> 1; if (pts[m].x < xv) a = m; else b = m; }
    return Math.abs(pts[a].x - xv) <= Math.abs(pts[b].x - xv) ? pts[a] : pts[b];
  }
  onMove(e) {
    if (this.empty) return;
    const rect = this.canvas.getBoundingClientRect();
    const xv = this.x0 + (e.clientX - rect.left - this.pad.l) / (this.w - this.pad.l - this.pad.r) * (this.x1 - this.x0);
    const lead = this.series.find((s) => s.tip) || this.series[0];
    const np = lead && this.nearest(lead, xv);
    if (!np) return;
    this.hoverX = np.x; this.draw();
    const lines = [];
    for (const s of this.series) {
      if (!s.tip) continue;
      const p = this.nearest(s, np.x);
      if (p && Math.abs(p.x - np.x) <= Math.max(1, (this.x1 - this.x0) * 0.02)) lines.push({ color: s.color, label: s.name, value: (s.format || this.opts.yFormat)(p.y) });
    }
    const title = (this.opts.xName || "Attempt") + " " + fmtInt(np.x) + (np.row && np.row.eval ? " (exam)" : "");
    if (lines.length) showTip(e.clientX, e.clientY, title, lines); else hideTip();
  }

  draw() {
    const { ctx, dpr, w, h, pad } = this;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = CC.mono;
    if (!(w > 10 && h > 10)) return;
    if (this.empty) {
      ctx.fillStyle = CC.text; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(this.opts.emptyText || "No data yet", w / 2, h / 2);
      return;
    }
    const plotW = w - pad.l - pad.r, plotH = h - pad.t - pad.b;
    ctx.textBaseline = "middle"; ctx.textAlign = "right";
    for (const t of niceTicks(this.y0, this.y1, Math.max(3, Math.round(plotH / 44)))) {
      const y = Math.round(this.Y(t)) + 0.5;
      if (y < pad.t - 1 || y > pad.t + plotH + 1) continue;
      ctx.strokeStyle = CC.grid; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
      ctx.fillStyle = CC.text; ctx.fillText((this.opts.axisFormat || axisNum)(t), pad.l - 8, y);
    }
    ctx.textBaseline = "top"; ctx.textAlign = "center";
    for (const t of niceTicks(this.x0, this.x1, Math.max(3, Math.round(plotW / 96)))) {
      const x = Math.round(this.X(t)) + 0.5;
      ctx.fillStyle = CC.text; ctx.fillText(Math.round(t).toLocaleString("en-US"), x, h - pad.b + 8);
    }
    ctx.strokeStyle = CC.axis; ctx.beginPath(); ctx.moveTo(pad.l, pad.t + plotH + 0.5); ctx.lineTo(w - pad.r, pad.t + plotH + 0.5); ctx.stroke();

    ctx.save();
    ctx.beginPath(); ctx.rect(pad.l, pad.t - 2, plotW + 2, plotH + 4); ctx.clip();
    for (const kind of ["dots", "line", "marks"]) for (const s of this.series) if (s.kind === kind) this["draw_" + kind](s);
    ctx.restore();

    if (this.hoverX !== null) {
      const x = Math.round(this.X(this.hoverX)) + 0.5;
      ctx.strokeStyle = "rgba(237,237,237,0.3)"; ctx.setLineDash([3, 4]);
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + plotH); ctx.stroke(); ctx.setLineDash([]);
      for (const s of this.series) {
        if (!s.tip || s.kind === "dots") continue;
        const p = this.nearest(s, this.hoverX);
        if (!p || p.x !== this.hoverX) continue;
        ctx.beginPath(); ctx.arc(this.X(p.x), this.Y(p.y), 4, 0, Math.PI * 2);
        ctx.fillStyle = CC.card; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = s.color; ctx.stroke();
      }
    }
  }
  draw_line(s) {
    const { ctx } = this;
    if (!s.points.length) return;
    ctx.lineJoin = "round"; ctx.lineCap = "round";
    ctx.globalAlpha = s.alpha === undefined ? 1 : s.alpha;
    ctx.lineWidth = s.width || 1.5; ctx.strokeStyle = s.color;
    ctx.beginPath();
    s.points.forEach((p, i) => { const x = this.X(p.x), y = this.Y(p.y); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
    ctx.stroke(); ctx.globalAlpha = 1;
    if (s.points.length === 1) { ctx.beginPath(); ctx.arc(this.X(s.points[0].x), this.Y(s.points[0].y), 3, 0, Math.PI * 2); ctx.fillStyle = s.color; ctx.fill(); }
  }
  draw_dots(s) {
    const { ctx } = this;
    ctx.globalAlpha = s.alpha === undefined ? 0.6 : s.alpha; ctx.fillStyle = s.color;
    const r = s.radius || 1.6;
    for (const p of s.points) { ctx.beginPath(); ctx.arc(this.X(p.x), this.Y(p.y), r, 0, Math.PI * 2); ctx.fill(); }
    ctx.globalAlpha = 1;
  }
  draw_marks(s) {
    const { ctx } = this;
    const r = s.radius || 3.5;
    ctx.lineWidth = 1.5; ctx.strokeStyle = s.color; ctx.fillStyle = CC.card;
    for (const p of s.points) {
      const x = this.X(p.x), y = this.Y(p.y);
      ctx.beginPath(); ctx.moveTo(x, y - r - 1); ctx.lineTo(x + r + 1, y); ctx.lineTo(x, y + r + 1); ctx.lineTo(x - r - 1, y); ctx.closePath();
      ctx.fill(); ctx.stroke();
    }
  }
}

/* ---- map drawing shared by Live and the track preview ---- */
function sizeCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1, host = canvas.parentElement;
  const w = host.clientWidth, h = host.clientHeight;
  canvas.width = Math.max(1, Math.round(w * dpr)); canvas.height = Math.max(1, Math.round(h * dpr));
  return { w, h, dpr };
}
function validPts(arr) { return Array.isArray(arr) ? arr.filter((p) => Array.isArray(p) && isNum(p[0]) && isNum(p[1])) : []; }
function makeView(W, H, pointLists, roadWidth, pad) {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const pts of pointLists) for (const p of pts) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
  if (!isFinite(x0)) return null;
  const m = Math.max(roadWidth ? roadWidth / 2 : 0, 1e-6);
  x0 -= m; x1 += m; y0 -= m; y1 += m;
  const bw = Math.max(x1 - x0, 1e-6), bh = Math.max(y1 - y0, 1e-6);
  const s = Math.min((W - pad * 2) / bw, (H - pad * 2) / bh);
  const ox = (W - bw * s) / 2, oy = (H - bh * s) / 2;
  return { W, H, s, PX: (p) => ox + (p[0] - x0) * s, PY: (p) => H - (oy + (p[1] - y0) * s),
           inv: (X, Y) => [x0 + (X - ox) / s, y0 + (H - Y - oy) / s] };
}
/* A close-up camera: the point c in the middle of the canvas, s pixels per metre. */
function followView(W, H, c, s) {
  return { W, H, s, PX: (p) => W / 2 + (p[0] - c[0]) * s, PY: (p) => H / 2 - (p[1] - c[1]) * s,
           inv: (X, Y) => [c[0] + (X - W / 2) / s, c[1] - (Y - H / 2) / s] };
}
function isClosedLine(track) {
  if (track.length < 3) return false;
  const a = track[0], b = track[track.length - 1];
  let seg = 0; const n = Math.min(track.length - 1, 19);
  for (let i = 1; i <= n; i++) seg += Math.hypot(track[i][0] - track[i - 1][0], track[i][1] - track[i - 1][1]);
  return Math.hypot(a[0] - b[0], a[1] - b[1]) < (seg / n) * 3;
}
function tracePath(ctx, view, pts, close) {
  ctx.beginPath();
  for (let i = 0; i < pts.length; i++) { const x = view.PX(pts[i]), y = view.PY(pts[i]); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); }
  if (close) ctx.closePath();
}
/* The road: neutral graphite with hairline edges and a dashed centre line. */
function drawRoad(ctx, view, track, roadWidth, closed, o) {
  if (track.length < 2) return;
  o = o || {};
  const px = Math.max(roadWidth ? roadWidth * view.s : 0, o.minRoad || 12);
  ctx.lineJoin = "round"; ctx.lineCap = "round";
  tracePath(ctx, view, track, closed); ctx.strokeStyle = "rgba(237,237,237,0.14)"; ctx.lineWidth = px + 2; ctx.stroke();
  tracePath(ctx, view, track, closed); ctx.strokeStyle = "#232325"; ctx.lineWidth = px; ctx.stroke();
  if (!o.noCentre) {
    tracePath(ctx, view, track, closed); ctx.strokeStyle = "rgba(237,237,237,0.16)"; ctx.lineWidth = 1;
    ctx.setLineDash([6, 8]); ctx.stroke(); ctx.setLineDash([]);
  }
  // start line: a short bar across the road at the first point
  const a = track[0], b = track[Math.min(3, track.length - 1)];
  const ax = view.PX(a), ay = view.PY(a), dx = view.PX(b) - ax, dy = view.PY(b) - ay, L = Math.hypot(dx, dy) || 1;
  const nx = -dy / L, ny = dx / L, half = px / 2 + 3;
  ctx.beginPath(); ctx.moveTo(ax + nx * half, ay + ny * half); ctx.lineTo(ax - nx * half, ay - ny * half);
  ctx.strokeStyle = CC.ink; ctx.lineWidth = 2; ctx.lineCap = "butt"; ctx.stroke(); ctx.lineCap = "round";
}

/* A Trackmania Stadium look for a real map: the game's 32 m block grid on the ground, a road
   band around the recorded racing line, white edge lines, red and white kerbs where the road
   bends, chequered start and finish, and a mark every 500 m. widthM is the road width in metres. */
const STADIUM = { block: 32, kerbCurve: 0.005 };
function stadiumEdges(track, half) {
  const n = track.length, L = [], R = [], curve = [];
  for (let i = 0; i < n; i++) {
    const a = track[Math.max(0, i - 2)], b = track[Math.min(n - 1, i + 2)];
    let dx = b[0] - a[0], dy = b[1] - a[1]; const d = Math.hypot(dx, dy) || 1; dx /= d; dy /= d;
    L.push([track[i][0] - dy * half, track[i][1] + dx * half]);
    R.push([track[i][0] + dy * half, track[i][1] - dx * half]);
    const p = track[Math.max(0, i - 3)], q = track[i], r = track[Math.min(n - 1, i + 3)];
    const h1 = Math.atan2(q[1] - p[1], q[0] - p[0]), h2 = Math.atan2(r[1] - q[1], r[0] - q[0]);
    let dh = h2 - h1; while (dh > Math.PI) dh -= 2 * Math.PI; while (dh < -Math.PI) dh += 2 * Math.PI;
    const run = Math.hypot(q[0] - p[0], q[1] - p[1]) + Math.hypot(r[0] - q[0], r[1] - q[1]);
    curve.push(run > 0 ? dh / run : 0);   // + bends left, - bends right (radians per metre)
  }
  return { L, R, curve };
}
function drawStadium(ctx, view, track, widthM, o) {
  if (track.length < 2) return;
  o = o || {};
  const half = widthM / 2, px = widthM * view.s;
  // ground grid: one square per Trackmania block
  const B = STADIUM.block;
  if (B * view.s >= 7) {
    const [ax, ay] = view.inv(0, view.H), [bx, by] = view.inv(view.W, 0);
    ctx.strokeStyle = "rgba(237,237,237,0.035)"; ctx.lineWidth = 1; ctx.beginPath();
    for (let x = Math.ceil(ax / B) * B; x <= bx; x += B) { const X = Math.round(view.PX([x, 0])) + 0.5; ctx.moveTo(X, 0); ctx.lineTo(X, view.H); }
    for (let y = Math.ceil(ay / B) * B; y <= by; y += B) { const Y = Math.round(view.PY([0, y])) + 0.5; ctx.moveTo(0, Y); ctx.lineTo(view.W, Y); }
    ctx.stroke();
  }
  ctx.lineJoin = "round"; ctx.lineCap = "round";
  // white edge lines show as a thin rim around the asphalt
  tracePath(ctx, view, track, false); ctx.strokeStyle = "rgba(225,225,225,0.55)"; ctx.lineWidth = px + Math.max(1.5, 0.5 * view.s); ctx.stroke();
  tracePath(ctx, view, track, false); ctx.strokeStyle = "#29292c"; ctx.lineWidth = px; ctx.stroke();
  // kerbs on the outside of each bend, in 4 m stripes
  const { L, R, curve } = stadiumEdges(track, half);
  const kw = Math.max(2, 1.6 * view.s);
  ctx.lineCap = "butt"; ctx.lineWidth = kw;
  for (let i = 1; i < track.length; i++) {
    const c = (curve[i - 1] + curve[i]) / 2;
    if (Math.abs(c) < STADIUM.kerbCurve) continue;
    const E = c > 0 ? R : L;                         // the outside of a left bend is its right side
    ctx.strokeStyle = i % 2 ? "rgba(214,72,72,0.85)" : "rgba(232,232,232,0.85)";
    ctx.beginPath(); ctx.moveTo(view.PX(E[i - 1]), view.PY(E[i - 1])); ctx.lineTo(view.PX(E[i]), view.PY(E[i])); ctx.stroke();
  }
  ctx.lineCap = "round";
  // chequered bars at the start and the finish
  const chequer = (i, j) => {
    const a = track[i], b = track[j];
    let dx = b[0] - a[0], dy = b[1] - a[1]; const d = Math.hypot(dx, dy) || 1; dx /= d; dy /= d;
    const nx = -dy, ny = dx, cells = 8, sq = widthM / cells;
    for (let row = 0; row < 2; row++) for (let k = 0; k < cells; k++) {
      const off = -half + k * sq, fw = row * sq;
      const P = (u, v) => [a[0] + nx * u + dx * v, a[1] + ny * u + dy * v];
      const pts = [P(off, fw), P(off + sq, fw), P(off + sq, fw + sq), P(off, fw + sq)];
      ctx.fillStyle = (k + row) % 2 ? "#ededed" : "#101011";
      ctx.beginPath(); pts.forEach((p, m) => m ? ctx.lineTo(view.PX(p), view.PY(p)) : ctx.moveTo(view.PX(p), view.PY(p)));
      ctx.closePath(); ctx.fill();
    }
  };
  chequer(0, Math.min(2, track.length - 1));
  chequer(track.length - 1, Math.max(0, track.length - 3));
  // distance marks every 500 m, set just outside the road
  if (o.marks !== false) {
    ctx.font = CC.mono; ctx.fillStyle = "rgba(237,237,237,0.42)"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    let dist = 0, next = 500;
    for (let i = 1; i < track.length; i++) {
      dist += Math.hypot(track[i][0] - track[i - 1][0], track[i][1] - track[i - 1][1]);
      if (dist >= next) {
        const e = curve[i] > 0 ? R[i] : L[i], c = track[i];
        const vx = e[0] - c[0], vy = e[1] - c[1], vl = Math.hypot(vx, vy) || 1;
        const lab = [e[0] + vx / vl * (14 / view.s + 2), e[1] + vy / vl * (14 / view.s + 2)];
        ctx.fillText(next >= 1000 ? (next / 1000) + " km" : next + " m", view.PX(lab), view.PY(lab));
        next += 500;
      }
    }
  }
}
