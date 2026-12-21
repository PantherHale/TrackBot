/* TrackBot Studio: Jobs page (every program this server started) and the Tests page. */
"use strict";

const KIND = { train: "Training", continue: "Continue", exam: "Exam", tm_check: "Connection check", record_line: "Record line", tests: "Tests" };
const STATUS = { running: "Running", finished: "Finished", failed: "Failed", stopped: "Stopped" };

function testSummary(job) {
  const text = (job.tail || []).join("\n");
  if (job.status === "running") return { text: "Running", cls: "" };
  const pass = /(\d+) passed/.exec(text), fail = /(\d+) failed/.exec(text), err = /(\d+) errors?/.exec(text), t = /in ([\d.]+)s/.exec(text);
  const took = t ? " in " + t[1] + " s" : "";
  if (fail || err) return { text: `${fail ? fail[1] + " failed" : ""}${fail && err ? ", " : ""}${err ? err[1] + " errors" : ""}${pass ? ", " + pass[1] + " passed" : ""}${took}`, cls: "fail" };
  if (pass && job.status === "finished") return { text: `${pass[1]} passed${took}`, cls: "pass" };
  if (job.status === "stopped") return { text: "Stopped before it finished", cls: "" };
  return { text: "Did not complete (exit code " + job.exit_code + ")", cls: "fail" };
}
const examLines = (job) => (job.tail || []).filter((l) => /^(Exam on|AI brain|hand-written)/.test(l));

const Jobs = (() => {
  let sel = null, detail = null, listSig = "", logSig = "", prev = null;
  const nowFirstLine = (j) => (j.run ? `${KIND[j.kind] || j.kind} ${j.run}` : j.label);

  function statusEl(j) {
    const sp = el("span", "st" + (j.status === "failed" ? " failed" : ""));
    sp.append(el("span", "dot" + (j.status === "running" ? " live" : "")), document.createTextNode(j.status === "failed" ? `Failed, exit ${j.exit_code}` : (j.stop_requested && j.status === "running" ? "Stopping" : STATUS[j.status] || j.status)));
    return sp;
  }

  function renderList() {
    const jobs = state.jobs;
    $("jobsEmpty").hidden = jobs.length > 0;
    const sig = JSON.stringify(jobs.map((j) => [j.id, j.status, j.stop_requested, Math.floor(j.elapsed_s / 5)])) + sel;
    if (sig === listSig) return; listSig = sig;
    if (!sel && jobs.length) sel = (jobs.find((j) => j.status === "running") || jobs[0]).id;
    const ul = $("jobList"); ul.replaceChildren();
    for (const j of jobs) {
      const li = el("li"), b = el("button", "jobbtn"); b.type = "button"; b.setAttribute("aria-pressed", String(j.id === sel));
      b.append(el("span", "l1", nowFirstLine(j)), statusEl(j), el("span", "l2", j.command), el("span", "el", fmtDuration(j.elapsed_s) + (j.status === "running" ? " so far" : "")));
      b.addEventListener("click", () => { sel = j.id; listSig = ""; renderList(); loadDetail(); });
      li.appendChild(b); ul.appendChild(li);
    }
  }

  async function loadDetail() {
    if (!sel) { detail = null; renderLog(); return; }
    const id = sel;
    try { const d = await api("GET", `/api/job/${id}?tail=60`); if (id === sel) { detail = d; renderLog(); } }
    catch (e) { if (id === sel) { detail = null; renderLog(); } }
  }
  function renderLog() {
    const j = detail;
    $("btnJobStop").hidden = !(j && j.status === "running");
    if (!j) { setText($("logHead"), "Pick a job to see its output."); $("logBody").textContent = ""; return; }
    setText($("logHead"), `${nowFirstLine(j)} · started ${j.started.replace("T", " ")} · ${fmtDuration(j.elapsed_s)}${j.status === "running" ? " so far" : ""}${j.exit_code !== null ? " · exit code " + j.exit_code : ""}`);
    const text = (j.tail || []).join("\n") || (j.status === "running" ? "No output yet." : "No output.");
    const sig = j.id + text;
    if (sig === logSig) return; logSig = sig;
    const log = $("logBody"), stick = log.scrollTop + log.clientHeight >= log.scrollHeight - 24;
    log.textContent = text;
    if (stick) log.scrollTop = log.scrollHeight;
  }
  $("btnJobStop").addEventListener("click", async () => {
    if (!sel) return;
    try { const r = await api("POST", `/api/job/${sel}/stop`, {}); toast(r.message || "Stopping.", "ok"); pollJobs(); loadDetail(); }
    catch (e) { toast(e.message, "error"); }
  });

  /* ---------- toasts when a job ends ---------- */
  function announce(list) {
    if (prev === null) { prev = {}; for (const j of list) prev[j.id] = j.status; return; }
    for (const j of list) {
      if (prev[j.id] === "running" && j.status !== "running") {
        const open = { label: "Open jobs", run: () => { goto("jobs"); Jobs.focus(j.id); } };
        if (j.status === "failed") toast(`${nowFirstLine(j)} failed (exit code ${j.exit_code}).`, "error", open);
        else if (j.status === "stopped") toast(`${nowFirstLine(j)} was stopped.`, "ok");
        else if (j.kind === "exam") toast(examLines(j).find((l) => l.startsWith("AI brain")) || `Exam for "${j.run}" finished.`, "ok", open);
        else if (j.kind === "tests") { const s = testSummary(j); toast("Tests: " + s.text, s.cls === "fail" ? "error" : "ok", open); }
        else toast(`${nowFirstLine(j)} finished.`, "ok");
      }
      prev[j.id] = j.status;
    }
  }

  Studio.on("jobs", (list) => {
    announce(list);
    if (currentPage === "jobs") { renderList(); loadDetail(); }
    if (currentPage === "tests") renderTests();
  });
  Studio.on("page", (n) => { if (n === "jobs") { listSig = ""; renderList(); loadDetail(); } if (n === "tests") renderTests(); });

  /* ---------- Tests page ---------- */
  let testSig = "";
  async function renderTests() {
    const runs = state.jobs.filter((j) => j.kind === "tests");
    const latest = runs[0];
    $("btnTests").disabled = !!(latest && latest.status === "running");
    setText($("btnTests"), latest && latest.status === "running" ? "Tests running" : "Run tests");
    const hist = $("testHist");
    const sig = JSON.stringify(runs.map((j) => [j.id, j.status, (j.tail || []).slice(-1)[0]]));
    if (sig !== testSig) {
      testSig = sig; hist.replaceChildren();
      if (runs.length < 2) hist.appendChild(el("li", "", runs.length ? "No earlier runs" : "None since the server started"));
      for (const j of runs.slice(1, 7)) { const s = testSummary(j), li = el("li"); li.append(el("span", s.cls === "pass" ? "p" : s.cls === "fail" ? "f" : "", s.text), el("span", "", j.started.slice(11))); hist.appendChild(li); }
    }
    if (!latest) { setText($("testSum"), "Not run yet"); $("testSum").className = "testsum"; $("testLog").textContent = ""; return; }
    try {
      const d = await api("GET", `/api/job/${latest.id}?tail=60`), s = testSummary(d);
      setText($("testSum"), s.text); $("testSum").className = "testsum " + s.cls;
      const log = $("testLog"), text = (d.tail || []).join("\n"), stick = log.scrollTop + log.clientHeight >= log.scrollHeight - 24;
      if (log.textContent !== text) { log.textContent = text; if (stick) log.scrollTop = log.scrollHeight; }
    } catch (e) { /* offline */ }
  }
  $("btnTests").addEventListener("click", async () => {
    $("btnTests").disabled = true;
    try { await api("POST", "/api/tests", {}); toast("Tests started. It takes about 15 seconds.", "ok"); await pollJobs(); renderTests(); }
    catch (e) { toast(e.message, "error"); $("btnTests").disabled = false; }
  });

  return { focus(id) { sel = id; listSig = ""; renderList(); loadDetail(); } };
})();
