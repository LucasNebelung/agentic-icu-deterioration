// The Status Review console as one HTML file to send by e-mail (tools/export_console_html.py; 2026-11-08).
// app.js, index.html and style.css are the console's own,
// unchanged. This script stands in for the server: it answers app.js's fetch("/session"), fetch("/case?i=N")
// and fetch("/submit") from the half hours packed into the file, and keeps the answers in this browser
// (localStorage). The bar at the bottom left downloads them as one file, which goes back by e-mail and into
// runs/reviews through bin/import_console_answers.py - the same records the server would have written.
(() => {
  "use strict";
  const BUNDLE_ID = "review-bundle";
  let bundle = null;
  const ready = (async () => {
    const b64 = document.getElementById(BUNDLE_ID).textContent.trim();
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    bundle = JSON.parse(await new Response(stream).text());
    load();
    return bundle;
  })();

  // ------------------------------------------------------------------ answers in this browser
  let answers = [];                 // every save, in order, corrections included (append-only, as the server's file)
  let storageOk = true;
  let downloaded = false;           // the answers file was saved at least once since the last answer
  const started = {};               // first time each half hour was opened, for elapsed_seconds_since_open
  const storeKey = () => `status-review:${bundle.set}:${bundle.operator}:${bundle.run_id}`;
  function load() {
    // file.html#reset (2026-11-09): wipes
    // this file's answers in this browser after a confirmation. Not linked anywhere, so a physician cannot hit it.
    if (location.hash === "#reset") {
      history.replaceState(null, "", location.pathname + location.search);
      let ok = false;
      try { ok = window.confirm(`Delete every answer this browser holds for ${bundle.operator} in this file? `
                                + "This cannot be undone. Download them first if you still need them."); } catch (e) { ok = false; }
      if (ok) { try { localStorage.removeItem(storeKey()); } catch (e) { /* nothing stored */ } }
    }
    try {
      const raw = localStorage.getItem(storeKey());
      const stored = raw ? JSON.parse(raw) : {};
      answers = stored.answers || [];
      downloaded = !!stored.downloaded;
    } catch (e) { storageOk = false; answers = []; }
  }
  function persist() {
    try { localStorage.setItem(storeKey(), JSON.stringify({ answers, downloaded })); storageOk = true; }
    catch (e) { storageOk = false; }
  }
  const keyOf = (i) => `${bundle.queue[i][0]}/${bundle.queue[i][1]}`;
  function latest() {
    const out = {};
    for (const a of answers) out[`${a.alias}/${a.window_id}`] = a;
    return out;
  }
  const answered = (saved) => bundle.queue.filter((q, i) => saved[keyOf(i)]).length;
  const allDone = (saved) => answered(saved) >= bundle.queue.length;
  const frontier = (saved) => {
    const i = bundle.queue.findIndex((_, k) => !saved[keyOf(k)]);
    return i < 0 ? bundle.queue.length : i;
  };
  function navigation(saved) {
    return bundle.navigation.map((n, i) => ({ ...n, reviewed: !!saved[keyOf(i)] }));
  }

  // ------------------------------------------------------------------ the server's three answers
  const valueOf = (ref) => bundle.values[ref];
  function knownAt(r, end) {             // label_review_gui.known
    return r.t !== null && r.t !== undefined && r.t < end && r.a !== null && r.a !== undefined && r.a < end;
  }
  function casePayload(index, saved) {
    if (!Number.isInteger(index) || index < 0 || index >= bundle.queue.length) throw new Error("Unknown review window.");
    if (index > frontier(saved)) {
      throw new Error("Half hours are answered in time order: this one opens once the ones before it are answered.");
    }
    const refs = bundle.cases[index], out = {};
    for (const k of bundle.case_keys) if (k in refs) out[k] = valueOf(refs[k]);
    const end = out.window.end_min;
    out.records = out.records.map((r) => ({ ...r, known: knownAt(r, end) }));
    const prior = saved[keyOf(index)];
    out.navigation = navigation(saved);
    out.saved_review = prior ? prior.review : null;
    out.revision = prior ? prior.revision : 0;
    if (out.sitting_info) {
      const info = JSON.parse(JSON.stringify(out.sitting_info));
      for (const seg of info.sitting) {
        seg.done = bundle.queue.filter((q, i) => q[0] === seg.alias_key && saved[keyOf(i)]).length;
        delete seg.alias_key;
      }
      info.frontier = frontier(saved);
      out.sitting_info = info;
    }
    if (!(keyOf(index) in started)) started[keyOf(index)] = Date.now();
    return out;
  }
  function submit(body, saved) {
    const index = body.index;
    if (!Number.isInteger(index) || index < 0 || index >= bundle.queue.length) throw new Error("Unknown review window.");
    if (index > frontier(saved)) {
      throw new Error("Half hours are answered in time order: this one opens once the ones before it are answered.");
    }
    const [alias, wid] = bundle.queue[index];
    const prior = saved[keyOf(index)], revision = prior ? prior.revision : 0;
    if (body.expected_revision !== revision) throw new Error("This review changed in another tab. Reload before saving.");
    const review = body.review || {};
    const label = (review.patient_status || {}).label;
    if (!["improving", "stable", "deteriorating"].includes(label)) throw new Error("Choose one of the three answers.");
    const wasDone = allDone(saved);
    answers.push({
      index, alias, window_id: wid, revision: revision + 1, review,
      written_at: new Date().toISOString(),
      elapsed_seconds_since_open: Math.round((Date.now() - (started[keyOf(index)] || Date.now())) / 10) / 100,
    });
    downloaded = false;
    persist();
    renderBar();
    const now = latest();
    // the last half hour just answered (not a later correction): thank and say where the file goes
    if (!wasDone && allDone(now)) setTimeout(showDone, 450);
    return { ok: true, revision: revision + 1, navigation: navigation(now) };
  }

  const json = (value, status = 200) => new Response(JSON.stringify(value),
    { status, headers: { "Content-Type": "application/json" } });
  const realFetch = window.fetch.bind(window);
  window.fetch = async (input, init = {}) => {
    const url = typeof input === "string" ? input : input.url;
    const path = url.replace(/^https?:\/\/[^/]+/, "");
    if (!/^\/(session|case|submit|switch)\b/.test(path)) return realFetch(input, init);
    await ready;
    try {
      const saved = latest();
      if (path === "/session") {
        return json({ ...valueOf(bundle.session), navigation: navigation(saved),
                      validation_done: false });
      }
      if (path.startsWith("/case")) {
        const index = Number(new URLSearchParams(path.split("?")[1] || "").get("i"));
        return json(casePayload(index, saved));
      }
      if (path === "/submit") return json(submit(JSON.parse(init.body || "{}"), saved));
      return json({ error: "A validation session stays on its own queue." }, 400);
    } catch (e) {
      return json({ error: e.message }, 400);
    }
  };

  // ------------------------------------------------------------------ the answers bar
  function download() {
    const file = {
      format: "status_review_html_answers_v1", set: bundle.set, operator: bundle.operator,
      run_id: bundle.run_id, built_at: bundle.built_at, exported_at: new Date().toISOString(),
      half_hours: bundle.queue.length, blind: !!bundle.blind, answers,
    };
    const blob = new Blob([JSON.stringify(file, null, 1)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = fileName();
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
    downloaded = true;
    persist();
    const after = document.querySelector("#html-done .hd-after");
    if (after) after.hidden = false;
  }
  const fileName = () => `StatusReview_answers_${bundle.set}_${bundle.operator}.json`;
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  function mailto() {
    const subject = `Status Review answers ${bundle.operator}`;
    const text = `Hello,\n\nattached are my answers (${fileName()}, from my Downloads folder).\n\n`;
    return `mailto:${bundle.return_to}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(text)}`;
  }

  // ------------------------------------------------------------------ all done: thank you, and where the file goes
  function showDone() {
    let dlg = document.getElementById("html-done");
    if (!dlg) {
      dlg = document.createElement("dialog");
      dlg.id = "html-done";
      dlg.setAttribute("aria-labelledby", "hd-title");
      document.body.appendChild(dlg);
      dlg.addEventListener("click", (e) => {
        if (e.target.closest(".hd-dl")) download();
        if (e.target.closest(".hd-close") || e.target === dlg) dlg.close();
      });
    }
    const n = bundle.queue.length, to = bundle.return_to;
    dlg.innerHTML = `<div class="hd-check" aria-hidden="true">✓</div>
      <h2 id="hd-title">${n} of ${n} half hours done</h2>
      <p class="hd-thanks">Thank you!</p>
      <ol class="hd-steps">
        <li><b>Download your answers</b> - one small file, <code>${esc(fileName())}</code>.</li>
        ${to ? `<li><b>E-mail it back</b> as an attachment to <a href="${esc(mailto())}">${esc(to)}</a>.</li>`
             : "<li><b>E-mail it back</b> as an attachment.</li>"}
      </ol>
      <div class="hd-actions">
        <button type="button" class="hd-dl">Download answers</button>
        ${to ? `<a class="hd-mail" href="${esc(mailto())}">Open e-mail</a>` : ""}
        <button type="button" class="hd-close">Close</button>
      </div>
      <p class="hd-after" hidden>Downloaded - attach <code>${esc(fileName())}</code> from your Downloads folder to the e-mail.
        You can still change an answer; download again afterwards.</p>`;
    if (!dlg.open) dlg.showModal();
  }
  // A rebuilt file (same set, physician and half hours - e.g. new units, 2026-11-17) starts where the old one
  // stopped: the browser usually still holds the answers; where it does not (another browser, a browser that
  // keeps each file apart), the answers file downloaded from the old one is loaded here. Only while this file
  // holds no answer of its own, and only answers to the very same half hours (the run id).
  async function loadAnswers(file) {
    if (!file) return;
    let data = null;
    try { data = JSON.parse(await file.text()); } catch (e) { data = null; }
    if (!data || data.format !== "status_review_html_answers_v1" || !Array.isArray(data.answers)) {
      return window.alert("This is not an answers file of the Status Review.");
    }
    if (data.set !== bundle.set || data.operator !== bundle.operator) {
      return window.alert(`These answers are ${data.operator}'s for ${data.set}; this file is ${bundle.operator}'s for ${bundle.set}.`);
    }
    const same = data.answers.every((a) => (bundle.queue[a.index] || [])[0] === a.alias
      && (bundle.queue[a.index] || [])[1] === a.window_id);
    if (data.run_id !== bundle.run_id || !same) {
      return window.alert("These answers belong to other half hours than this file's. Please send the answers file back as it is.");
    }
    if (answers.length) return window.alert("This file already holds answers.");
    answers = data.answers;
    downloaded = true;
    persist();
    if (storageOk) return location.reload();
    window.alert("This browser does not keep answers, so they could not be loaded.");
  }
  function renderBar() {
    if (!bundle) return;
    let bar = document.getElementById("html-answers");
    if (!bar) {
      bar = document.createElement("div");
      bar.id = "html-answers";
      bar.innerHTML = `<span class="ha-count"></span><button type="button" class="ha-dl">Download answers</button>
        <button type="button" class="ha-load" hidden>Load earlier answers</button>
        <input type="file" class="ha-file" accept=".json,application/json" hidden>
        <span class="ha-note"></span>`;
      document.body.appendChild(bar);
      bar.querySelector(".ha-dl").addEventListener("click", download);
      bar.querySelector(".ha-load").addEventListener("click", () => bar.querySelector(".ha-file").click());
      bar.querySelector(".ha-file").addEventListener("change", (e) => loadAnswers(e.target.files[0]));
    }
    const saved = latest();
    const scored = answered(saved);
    const done = scored >= bundle.queue.length;
    bar.classList.toggle("ha-done", done);
    bar.querySelector(".ha-count").textContent = `${scored} of ${bundle.queue.length} half hours answered`;
    bar.querySelector(".ha-load").hidden = answers.length > 0;
    // the note only when it asks for something; otherwise the bar stays one small line over the record
    const note = !storageOk ? "This browser does not keep the answers: download them before closing."
      : done ? `All done. Download the answers and send the file back by e-mail${
        bundle.return_to ? ` to <a href="${esc(mailto())}">${esc(bundle.return_to)}</a>` : ""}.` : "";
    bar.querySelector(".ha-note").innerHTML = note;
    bar.querySelector(".ha-note").hidden = !note;
    bar.title = storageOk ? "Your answers are kept in this browser: you can close the file and go on later." : "";
  }
  // reopened when all is answered but the answers were never downloaded since: the window again
  const start = () => { renderBar(); if (allDone(latest()) && !downloaded) setTimeout(showDone, 900); };
  ready.then(() => {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }).catch((e) => {
    document.body.insertAdjacentHTML("afterbegin",
      `<p style="padding:16px;color:#b00">This file could not be opened in this browser (${String(e)}). Please use a current Chrome, Edge, Firefox or Safari.</p>`);
  });
  window.__statusReviewHtml = { ready, latest: () => latest(), answers: () => answers, download, showDone, loadAnswers };
})();
