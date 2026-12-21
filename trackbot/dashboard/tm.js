/* TrackBot Studio: Trackmania page. A live setup checklist plus the two game helpers. */
"use strict";

const TM = (() => {
  const api_ = { status: null };
  const portValue = () => { const p = Number($("tmPort").value); return Number.isInteger(p) && p >= 1024 && p <= 65535 ? p : 8478; };

  async function refresh() {
    try { api_.status = await api("GET", "/api/tm/status?port=" + portValue()); }
    catch (e) { /* the side bar shows when the server is gone */ }
    TMApi.status = api_.status;
    if (currentPage === "trackmania") render();
    return api_.status;
  }
  const TMApi = { status: null, refresh };

  const ITEMS = [
    ["tmloader", "TMLoader is installed", "TMLoader is the launcher that starts the game with add-ons. Install it from the downloads folder and keep the default install folder. Step 2 of the guide."],
    ["plugin", "The Python link plugin is in place", "Copy the plugin file Python_Link.as into the TMInterface Plugins folder. Steps 3 and 4 of the guide."],
    ["calibration", "The steering direction is measured", "Open the game on a map, then press Run connection check. It measures which way the car turns and saves the result. Step 7 of the guide."],
    ["lines", "A racing line is recorded", "Press Record racing line and drive the map once with the keyboard. The route is saved and used to measure progress. Step 8 of the guide."],
    ["port", "The game answers on its port", "Start the game from TMLoader with TMInterface and the plugin, then open a map. This stays unticked while the game is closed, which is normal. Steps 5 and 6 of the guide."],
  ];
  function detailOf(key, s) {
    if (key === "tmloader" || key === "plugin") return s[key].path;
    if (key === "calibration") return s.calibration.ok ? `flip_z = ${s.calibration.flip_z}` : s.calibration.path;
    if (key === "lines") return s.lines.ok ? `${s.lines.items.length} saved in ${s.lines.path}` : s.lines.path;
    return `127.0.0.1:${s.port.port}`;
  }

  function render() {
    const s = api_.status;
    const ul = $("tmList"); ul.replaceChildren();
    if (!s) { ul.appendChild(el("li", "empty-note", "Checking")); return; }
    $("tmDoc").textContent = s.setup_doc;
    let done = 0, firstTodo = null;
    for (const [key, title, next] of ITEMS) {
      const ok = !!s[key].ok; if (ok) done++; else if (!firstTodo) firstTodo = title;
      const li = el("li", ok ? "ok" : "todo");
      li.appendChild(svgIcon(ok ? "check" : "circle"));
      const body = el("div");
      const t = el("div", "", title); t.appendChild(el("span", "sr-only", ok ? " (done)" : " (not done)"));
      body.append(t, el("div", "detail", detailOf(key, s)));
      if (!ok) body.appendChild(el("p", "next", next));
      li.appendChild(body); ul.appendChild(li);
    }
    setText($("tmCount"), `${done} of ${ITEMS.length} ready`);
    setText($("tmSub"), done === ITEMS.length ? "Everything is ready. Train on a racing line from the Train page." : "Next: " + firstTodo.charAt(0).toLowerCase() + firstTodo.slice(1));

    const lines = $("tmLines"); lines.replaceChildren();
    const items = s.lines.items;
    setText($("tmLinesMeta"), items.length ? `${items.length} saved` : "none yet");
    if (!items.length) lines.appendChild(el("li", "empty-note", "No racing line yet. Record one with the form above."));
    for (const l of items) {
      const li = el("li");
      li.append(el("span", "nm", l.name), el("span", "len", l.length_m ? fmtInt(l.length_m) + " m" : "length unknown"));
      const b = el("button", "btn small", "Train on this line"); b.type = "button";
      b.addEventListener("click", () => { Train.prefill({ env: "tm", line: l.name }); goto("train"); });
      li.appendChild(b); lines.appendChild(li);
    }
  }

  async function start(path, body, label, btn) {
    btn.disabled = true;
    try {
      const res = await api("POST", path, body);
      toast(label + " started.", "ok", { label: "See output", run: () => { goto("jobs"); Jobs.focus(res.job.id); } });
      pollJobs();
    } catch (e) { toast(e.message, "error"); }
    finally { btn.disabled = false; }
  }
  $("btnTmCheck").addEventListener("click", () => start("/api/tm/check", { port: portValue() }, "Connection check", $("btnTmCheck")));
  $("btnTmRecord").addEventListener("click", () => {
    const name = $("tmLineName").value.trim();
    const bad = !/^[A-Za-z0-9_-]{1,40}$/.test(name);
    $("tmLineErr").textContent = bad ? "Use 1 to 40 letters, digits, _ or -. No spaces." : "";
    $("tmLineName").setAttribute("aria-invalid", String(bad));
    if (!bad) start("/api/tm/record", { name, port: portValue() }, "Recording", $("btnTmRecord"));
  });
  $("tmPort").addEventListener("change", refresh);

  Studio.on("page", (n) => { if (n === "trackmania") { render(); refresh(); } });
  setInterval(() => { if (currentPage === "trackmania" && !document.hidden) refresh(); }, 4000);
  return TMApi;
})();
