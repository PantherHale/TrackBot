/* TrackBot Studio help: a small "?" button next to things that need a plain-English
   explanation. Hover, focus (Tab) or click it; Escape closes. One sentence each. */
"use strict";

const HELP = {
  "stat.episodes": "Attempts: how many times the driver has tried the track from the start. The technical word for one attempt is an episode.",
  "stat.steps": "Steps: the tiny moments the driver has lived through so far. It presses a button 20 times per second of game time and learns from every step.",
  "stat.finishes": "Finishes: attempts where the car made it all the way round. More finishes means it is learning the track.",
  "stat.best": "Best time: the fastest finished lap. Purple is the best ever in this run, green means a new best that beat the one before.",
  "stat.eps": "Random-button chance, called epsilon: how often the driver presses a random button on purpose to discover new things. It starts high and shrinks as the driver gets confident.",
  "stat.sps": "Steps per second: how fast the computer is learning. Higher means more practice per minute.",
  "chart.curve": "Progress is how much of the track the car completed in each attempt, and Reward is the score the driver tries to maximise. Both should rise over time.",
  "card.exams": "An exam is an attempt with no random buttons, so it shows what the driver can really do. One runs every 10 attempts.",
  "card.recent": "The latest attempts, one per row. The time only shows when the car finished the lap.",
  "card.settings": "The learning method and every setting that differs from the standard value. The standard values are the ones that normally work.",
  "card.signals": "Two inner numbers of the brain, for the curious. The learning curve above is the one that matters.",
  "chart.loss": "Loss: how wrong the brain's guesses were when it reviewed its memory. It should fall and then settle.",
  "chart.q": "Q value: how good the brain thinks its situation is, in reward points. It climbs as the driver learns that finishing pays off.",
  "live.paths": "The last few laps the trainer saved. Pick one to replay it, or leave Follow newest on to always see the latest.",
  "live.legend": "The trail is colored by speed: blue is slow, orange is fast. The numbers show the speed range of this lap.",
  "chart.speed": "How fast the car went at each moment of the lap. Click the chart to jump to that moment in the replay.",
  "train.env": "Simulator is a practice track inside this computer, fast and safe. Trackmania trains in the real game, which needs the setup on the Trackmania page.",
  "train.track": "Which practice track the driver learns on. Aurora Ring is a circuit with varied corners; the numbered tracks are random shapes.",
  "train.line": "The racing line is a path you recorded once by driving the map. The bot uses it to measure how far along the track it is.",
  "train.algo": "The learning method. They all learn by trial and error; they differ in how they judge which moves were good. If unsure, keep the default.",
  "train.run": "A name for this training so you can find it later, how long it may run, and optionally a head start from an earlier brain.",
  "train.name": "Letters, digits, dash, dot and underscore only. A name that already exists is not allowed.",
  "train.minutes": "How long to train before it stops by itself. 30 minutes shows early learning; several hours gives a good driver.",
  "train.from": "Starts the new run with the driving skill of an older run instead of from zero. Useful on a new track.",
  "train.settings": "Fine controls of the learning. Each one shows its standard value, and a changed value is marked. You can leave all of them alone.",
  "train.cmd": "The exact command that will run on this laptop. You never need to type it; it is shown so you can see what the buttons do.",
  "tm.port": "The door the game listens on for the bot. The standard 8478 is right unless you changed it in the game.",
  "tm.speed": "How many times faster than real time the game runs. One game step must last longer than the bot's work per step, or the game drops button presses. With lessons in their own thread (async_learn) that work is only picking a button; without it, it includes a lesson (1.3 is safe on this laptop).",
  "tm.limit": "An attempt is cut short after this many seconds. Use a longer time for long maps.",
  "tm.checklist": "Everything the driver needs before it can train in the real game. A tick means it is ready.",
  "tm.check": "A short test drive: the bot connects, accelerates and steers left, and measures which way the game turns the car.",
  "tm.record": "You drive the map once yourself. The route is saved as a racing line, which the bot uses as its ruler.",
  "tm.lines": "The racing lines saved on this computer. Train on one to teach the driver that map.",
  "runs.compare": "Tick two to four runs to lay their learning curves on top of each other. The run whose curve rises earlier and higher learns faster.",
  "jobs.output": "The last 60 lines the program printed. Training prints one line per attempt.",
  "tests.what": "Automatic checks that the simulator, the brain and the Trackmania link still work. All passed means nothing is broken.",
};

(() => {
  const pop = $("pop");
  let owner = null, pinned = false;

  function place(btn) {
    const r = btn.getBoundingClientRect();
    pop.hidden = false;
    const w = pop.offsetWidth, h = pop.offsetHeight;
    let x = r.left + r.width / 2 - w / 2;
    let y = r.bottom + 8;
    if (y + h > window.innerHeight - 8) y = r.top - h - 8;
    x = Math.max(8, Math.min(x, window.innerWidth - w - 8));
    pop.style.left = x + "px"; pop.style.top = Math.max(8, y) + "px";
  }
  function show(btn) {
    owner = btn;
    pop.textContent = btn.dataset.text;
    btn.setAttribute("aria-expanded", "true");
    place(btn);
  }
  function hide() {
    if (owner) owner.setAttribute("aria-expanded", "false");
    owner = null; pinned = false; pop.hidden = true;
  }

  window.helpButton = function (text) {
    const b = el("button", "help");
    b.type = "button";
    b.dataset.text = text;
    b.setAttribute("aria-label", "What is this? " + text);
    b.setAttribute("aria-expanded", "false");
    b.appendChild(svgIcon("help"));
    b.addEventListener("mouseenter", () => { if (!pinned) show(b); });
    b.addEventListener("mouseleave", () => { if (!pinned) hide(); });
    b.addEventListener("focus", () => { if (!pinned) show(b); });
    b.addEventListener("blur", () => hide());
    b.addEventListener("click", (e) => {
      e.preventDefault(); e.stopPropagation();
      if (pinned && owner === b) hide(); else { show(b); pinned = true; }
    });
    return b;
  };

  window.mountHelp = function (root) {
    for (const slot of (root || document).querySelectorAll(".help-slot[data-help]")) {
      if (slot.firstChild) continue;
      const text = HELP[slot.dataset.help];
      if (text) slot.appendChild(helpButton(text));
    }
  };

  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && owner) hide(); });
  document.addEventListener("click", () => { if (owner) hide(); });
  window.addEventListener("scroll", () => { if (owner) hide(); }, true);
  mountHelp();
})();
