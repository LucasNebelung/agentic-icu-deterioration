"use strict";
// The page is served under a strict CSP with script-src 'self', so there are no
// inline handlers anywhere: every interaction below is delegated from a
// container that exists in index.html.

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
// MIMIC notes carry [**...**] de-identification placeholders. They are not
// markdown emphasis and must not be rendered as bold; they are redactions.
const noteText = (s) => esc(s).replace(/\[\*\*(.*?)\*\*\]/g,
  (m, x) => `<span class="redact">${x.trim() || "redacted"}</span>`);
const icon = (key) => `<svg aria-hidden="true"><use href="#i-${key}"></use></svg>`;

function hhmm(min) {
  if (min == null) return "--:--";
  const neg = min < 0, a = Math.abs(min);
  // Days only for what lies well before the ICU (earlier admissions). Inside the
  // stay the clock stays in hours, or a 78 h window read "3 days after ICU" at
  // both ends.
  if (neg && a >= 72 * 60) {
    const d = Math.round(a / 1440);
    return `${d} day${d === 1 ? "" : "s"} ${neg ? "before" : "after"} ICU`;
  }
  return `${neg ? "-" : ""}${Math.floor(a / 60)}:${String(Math.floor(a % 60)).padStart(2, "0")}`;
}

const S = {
  token: null, mode: "independent", inspect: false,
  data: null, index: 0, navigation: [],
  review: null, revision: 0, dirty: false,
  problemChoice: null,   // "present" | "none" | "unassessable" | null
  expanded: new Set(),   // window_ids opened for full detail
  openNotes: new Set(),
  openEvidence: new Set(),  // AI problem keys whose evidence list is unfolded
  // The ladder is re-rendered on every keystroke that changes the form. It may
  // only scroll itself back to the current window when the window actually
  // changed, or reading ahead is impossible: every click bounced the reader
  // back to the half hour under review.
  scrolledFor: null,
};

// ---------------------------------------------------------------------------
// boot
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// geometry: computed positions and sizes, applied through the CSSOM
//
// The server's Content-Security-Policy is style-src 'self', which silently drops
// every inline style="" attribute. That had been hiding a bug for as long as
// the position strip existed - every window, pin and the cursor sat at left:0.
// Rather than loosen the policy, markup carries data-left / data-w / data-h /
// data-grow and they are applied here: setting el.style from script is allowed.
// ---------------------------------------------------------------------------
function applyGeometry(root) {
  for (const el of root.querySelectorAll("[data-left],[data-w],[data-h],[data-grow]")) {
    const d = el.dataset;
    if (d.left != null) el.style.left = d.left;
    if (d.w != null) el.style.width = d.w;
    if (d.h != null) el.style.height = d.h;
    if (d.grow != null) el.style.flexGrow = d.grow;
  }
}
// Every renderer writes innerHTML, and several re-render on every keystroke, so
// geometry is applied on each DOM change rather than remembered at each call
// site. Only childList is observed: setting a style is an attribute change and
// cannot loop back into this.
new MutationObserver((changes) => {
  for (const change of changes) {
    for (const node of change.addedNodes) {
      if (node.nodeType === 1) {
        applyGeometry(node);
        // a node replaced again before this callback ran has no parent left
        if (node.parentNode && node.matches("[data-left],[data-w],[data-h],[data-grow]")) applyGeometry(node.parentNode);
      }
    }
  }
}).observe(document.documentElement, { childList: true, subtree: true });

async function boot() {
  const session = await (await fetch("/session")).json();
  S.token = session.token; S.mode = session.mode; S.inspect = session.inspect;
  S.defs = session.definitions || null;
  // --oracle-validation: what the model behind the suggestion was asked, word for word (2026-11-11). Not in the
  // blind view, which shows nothing of the model.
  S.ovTask = (session.oracle_validation && session.oracle_validation.view !== "raw"
    && session.oracle_validation.task) || null;
  S.ovTaskView = S.ovTask ? session.oracle_validation.view : null;
  // The problem list is off unless the console was started with --ask-problems.
  S.askProblems = !!session.ask_problems;
  $("q-problems").hidden = !S.askProblems;
  $("review-form").classList.toggle("single", !S.askProblems);
  S.catalogue = session.catalogue || [];
  S.currentRun = session.current_run || null;
  renderDefinitions();
  S.navigation = session.navigation;
  S.developer = !!session.developer;
  // Physician validation: the record as the agent could read it, and one answer
  // per half hour - alone (P) or with the agent's assessment on screen (PA). The
  // server decides what is on the wire; the page only lays it out.
  S.validation = !!session.validation;
  S.arm = session.arm || null;           // "P" or "PA"; per half hour in a study
  S.study = session.study || null;
  S.traceOpened = false;
  // Developer: list only the patients the current prompt and teacher labelled.
  S.currentSpec = session.current_spec || null;
  S.latestOnly = false;
  if (S.developer) {
    try { S.latestOnly = localStorage.getItem(LATEST_STORE) === "1"; } catch (e) { /* off */ }
  }
  // An Oracle check is one fixed set: there is nothing to filter to the latest.
  S.oracleCheck = !!session.oracle_validation;
  document.body.classList.toggle("charts-apart", chartsApart());
  if (chartsApart()) {
    $("how-to").innerHTML = `Read down the stay, then press <b>Review this window</b> on a half hour
      to assess it. Vital signs, labs, drugs and ventilation open as charts from the half hour under
      review.`;
    $("help-read").innerHTML = `<b>Read the stay.</b> The synopsis at the top is the whole admission;
      below it, the notes and events of every half hour. The charts - vitals, labs and the record -
      open from the half hour under review, each in its own window.`;
  }
  // ... shown raw, with the Oracle's cited records, or with its suggested label
  S.ovView = session.oracle_validation ? session.oracle_validation.view : null;
  S.ovBlind = !!(session.oracle_validation && session.oracle_validation.blind);
  // --controls: some suggestions are deliberately wrong, and the physician is told so
  S.ovControls = !!(session.oracle_validation && session.oracle_validation.controls);
  // --time-critical: a second question, our 1C, yes or no (exploratory, 2026-11-04)
  S.askTc = !!(session.oracle_validation && session.oracle_validation.time_critical);
  $("q-tc").hidden = !S.askTc;
  if (S.askTc && S.defs && S.defs.time_critical_1c) {
    $("help-definitions").insertAdjacentHTML("beforeend", `<h3 class="help-h">2 &middot; Does the
      patient need a time-critical intervention?</h3><pre class="help-pre">${esc(
      S.defs.time_critical_1c.replace(/^### .*\n/, ""))}</pre>
      <p class="help-src">Our own question (1C), the text the Oracle receives.</p>`);
  }
  $("sw-latest").hidden = !S.developer || S.oracleCheck;
  if (S.developer) renderLatestSwitch();
  // The assessment opens when a half hour is chosen for review. A link that
  // names a window (#i=...) means "review this one", unless it says open=0.
  const linkHash = new URLSearchParams(location.hash.replace(/^#/, ""));
  S.panelOpen = linkHash.get("i") != null && linkHash.get("open") !== "0";
  // The panel sticks under the top bar; its height is measured, not guessed,
  // because the bar wraps to two rows on narrower screens.
  const bar = document.querySelector(".topbar");
  const setBar = () => document.documentElement.style.setProperty(
    "--topbar-h", `${bar ? bar.offsetHeight : 64}px`);
  setBar();
  if (bar && window.ResizeObserver) new ResizeObserver(setBar).observe(bar);
  syncStripHeight();
  if (window.ResizeObserver) new ResizeObserver(syncStripHeight).observe($("strip"));
  window.addEventListener("resize", syncStripHeight);
  // What each switch currently shows, and - per window, not per session -
  // whether it was on while that window was the one under review. A developer
  // may look at the labels on one window and work blind on the next, and the
  // saved record has to say which.
  S.show = { oracle: false, agent: false, ml: false, phys: false, tool: false };
  S.shown = { oracle: new Set(), agent: new Set(), ml: new Set(), phys: new Set(), tool: new Set() };
  if (S.developer) {
    try {
      const kept = JSON.parse(localStorage.getItem(SWITCH_STORE) || "{}");
      S.show.oracle = !!kept.oracle; S.show.agent = !!kept.agent; S.show.ml = !!kept.ml;
      S.show.phys = !!kept.phys; S.show.tool = !!kept.tool;
    } catch (e) { /* storage unavailable: start with both off */ }
    // A link can carry the view: #i=7&show=oracle,agent. It wins over what
    // this browser remembered, so a shared link shows what its sender saw.
    const linked = new URLSearchParams(location.hash.replace(/^#/, "")).get("show");
    if (linked != null) {
      const on = new Set(linked.split(",").map((x) => x.trim()));
      S.show.oracle = on.has("oracle"); S.show.agent = on.has("agent");
      S.show.ml = on.has("ml"); S.show.phys = on.has("phys"); S.show.tool = on.has("tool");
    }
    // Physician answers exist only on an Oracle check (the server sends them only there).
    $("sw-phys").hidden = !(session.oracle_validation || session.physician_answers);
    // The refit variants of the model tool exist only where Tool_Output_Variants.ipynb wrote them.
    $("sw-tool").hidden = !session.tool_variants;
    // Assisted mode shows the hindsight label by design; the switch says so
    // rather than pretending it can hide it.
    if (S.mode === "assisted") S.show.oracle = true;
  }
  $("switches").hidden = !S.developer;
  $("mode-badge").textContent = session.oracle_validation
    ? `Oracle validation${{ evidence: " · records picked out", suggestion: "",   // 2026-12-15: the plain name only
      crossover: " · crossover" }[S.ovView] || ""}${
      S.developer ? " · developer" : ""}`
    : S.validation
    ? (session.practice ? "Practice · not scored" : "Physician validation")
    : session.mode === "independent" ? "Independent" : "Assisted";
  $("preview-badge").hidden = !session.inspect;
  renderSupportHelp();
  const hash = new URLSearchParams(location.hash.replace(/^#/, ""));
  const asked = hash.get("i") == null ? null : Number(hash.get("i"));
  const first = S.navigation.findIndex((n) => !n.reviewed);
  if (S.validation && session.validation_done) {
    showValidationDone();
    return;
  }
  // Validation serves only the half hour under assessment: a link cannot pick
  // another one.
  await loadCase(S.validation ? first
    : asked != null ? asked : (first < 0 ? 0 : first));
  wire();
  requestAnimationFrame(() => document.body.classList.add("settled"));
}

async function loadCase(index) {
  const response = await fetch(`/case?i=${index}`);
  if (!response.ok) return fail((await response.json()).error);
  const data = await response.json();
  S.data = data; S.index = index; S.navigation = data.navigation;
  S.revision = data.revision; S.dirty = false;
  // Every half hour is open by default; the reader folds away what they have
  // read. Notes and reports still open one at a time ("Read whole note").
  S.collapsed = new Set(); S.openNotes = new Set();
  S.openEvidence = new Set();
  S.traceOpened = false;
  S.review = draftFrom(data);
  // Held separately from the review: "problems present, none added yet" and
  // "no acute problems" are the same two fields on the wire but different
  // answers on screen, and deriving the radio from the fields collapsed the
  // first into the second as soon as the form re-rendered.
  S.problemChoice = S.review.acute_problems_assessable === null ? null
    : S.review.acute_problems_assessable === false ? "unassessable"
      : S.review.acute_problems.length ? "present" : "none";
  $("workspace").hidden = false;
  renderSynopsis();
  renderBrief();
  renderHeader();
  renderStrip();
  // Layout first: the ladder anchors the panel and scrolls to the window,
  // and both depend on whether the panel is showing.
  setPanel(S.panelOpen, { quiet: true });
  renderLadder();
  renderJump();
  if (S.developer) noteShown();
  renderSwitches();
  renderAiPanel();
  renderAgentPanel();
  renderMlPanel();
  renderPhysPanel();
  renderToolPanel();
  renderRefDivider();
  renderDeveloper();
  renderValidation();
  renderSupport();
  renderForm();
  renderAdmission();
  if (VAL()) {
    renderValidationHelp(VAL().arm);
    renderPartBadge();
    openPartIntro();
  } else if (OV()) {
    openOvIntro();
  }
}

// --oracle-validation with a practice patient (practice.json): a start screen before it, and
// one when the first scored patient opens. Shown once per browser session.
function openOvIntro() {
  const ov = OV();
  if (!ov || !ov.sitting) return;
  const pt = ov.part;
  const practiceFirst = pt.practice && pt.patient_half_hour === 1;
  if (!practiceFirst && !pt.block_first) return;
  const key = `icu_gold_ov_${S.data.operator}_${pt.practice ? "practice" : "block" + pt.block}`;
  try { if (sessionStorage.getItem(key) === "1") return; } catch (e) { /* show it */ }
  const practice = ov.sitting.find((s) => s.practice);
  const n = practice ? practice.size : 0;
  const crossover = S.ovView === "crossover";
  const shown = pt.condition === "suggestion"
    ? `<p>In this block every half hour shows a model&rsquo;s <b>suggested answer</b>, preselected, with its
        reasoning and the records it rests on. Keep it if you agree, choose another if you do not.</p>`
    : `<p>In this block you see <b>no suggestion</b>: only the records the model picked out, written out above
        the question, and the whole record below. The direction is yours alone.</p>`;
  const copy = pt.practice
    ? { eyebrow: "Before the patients", title: "Practice patient · not scored",
        text: `<p>One practice patient, the same for every physician: ${n} half hour${n === 1 ? "" : "s"}.
          ${crossover ? `The first shows a model&rsquo;s suggested answer, preselected, with the records it rests
          on; the second only the records it picked out, and you decide on your own. The patients then
          come in two blocks in the same order: first with the suggestion, then records only.` : ""}</p>
          <p>Nothing here is scored. Use it to get used to the screens: the timeline, the charts and
          the panel above the question.</p>`,
        start: "Start the practice patient" }
    : { eyebrow: `Block ${pt.block} of ${pt.blocks}`,
        title: pt.condition === "suggestion" ? "With the suggestion" : "Records only",
        text: `${pt.block > 1 ? "<p><b>Take a short break before you start.</b></p>" : ""}${shown}`,
        start: `Start block ${pt.block}` };
  // The first window of the sitting also says what the model was asked (2026-11-11)
  const firstWindow = !!S.ovTask && (pt.practice || (!practice && pt.block_first && (pt.block || 1) === 1));
  $("part-dialog").classList.toggle("part-wide", firstWindow);
  $("part-eyebrow").textContent = copy.eyebrow;
  $("part-title").textContent = copy.title;
  $("part-text").innerHTML = copy.text + (firstWindow ? oracleTaskHtml({ first: true }) : "")
    + `<p class="part-note">Half hours come in time order. You can go
    back to change an answer; nothing ahead opens until the one before it is answered.</p>`;
  $("part-start").textContent = copy.start;
  $("part-start").onclick = () => {
    try { sessionStorage.setItem(key, "1"); } catch (e) { /* fine */ }
    $("part-dialog").close();
    if (S.bannerAfterIntro) { S.bannerAfterIntro = false; announcePatient(); }
  };
  if (!$("part-dialog").open) $("part-dialog").showModal();
}


// ---------------------------------------------------------------------------
// physician validation: P or P+A, one answer per half hour
//
// The record as the blinded agent could read it at the window edge and nothing
// after it (the server filters; the page never holds more). In arm P+A the
// agent's assessment is beside the question from the start. Nothing here ever
// shows the Oracle: it is the ground truth, scored afterwards.
// ---------------------------------------------------------------------------
const VAL = () => (S.data && S.data.validation) || null;

// Validation: the patient at the top - who, where, why they came in. Built from
// the admission record and the discharge letter's Chief Complaint only; the
// agent's Background carries the same facts.
function spanText(min) {
  const m = Math.max(0, Math.round(min));
  if (m >= 2880) return `${Math.round(m / 1440)} days`;
  return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`;
}

function renderAdmission() {
  const box = $("admission");
  const v = VAL();
  if (!v || !v.admission) { box.hidden = true; return; }
  const a = v.admission;
  const who = a.sex === "F" ? "woman" : a.sex === "M" ? "man" : "patient";
  const age = a.age == null ? "" : a.age >= 90 ? `${who} over 89` : `${Math.floor(a.age)}-year-old ${who}`;
  const facts = [
    a.chief_complaint ? ["Admitted with", noteText(a.chief_complaint)] : null,
    a.diagnosis ? ["Admission diagnosis", esc(sentence(a.diagnosis))] : null,
    // Under five minutes means the admission was recorded on arrival in the unit
    // (often after time in the emergency department), not a direct admission.
    a.pre_icu_min != null && a.pre_icu_min >= 5
      ? ["Before the ICU", `in hospital ${esc(spanText(a.pre_icu_min))}`] : null,
  ].filter(Boolean);
  box.innerHTML = `<div class="adm-who"><p class="eyebrow">${esc(S.data.patient.alias)}</p>
      <h2>${esc(age ? age.charAt(0).toUpperCase() + age.slice(1) : sentence(who))}
        <span>· ${esc(a.unit || "ICU")}</span></h2></div>
    <dl class="adm-facts">${facts.map(([k, x]) => `<div><dt>${k}</dt><dd>${x}</dd></div>`).join("")}</dl>
    <p class="adm-src">The chief complaint is the only line taken from the discharge letter; the rest of
      it is written after the stay and is not shown.</p>`;
  box.hidden = false;
}

// --study: where the physician is in the sitting - practice, block 1, the
// break, block 2 - in place of the patient picker, on every screen.
// The progress of a study sitting (VAL()) or of an Oracle validation set.
const PROGRESS = () => VAL() || (S.data && S.data.sitting_info) || null;
// --oracle-validation: half hours are answered in time order, and any answered one
// can be reopened and corrected. Past the first unanswered one nothing opens yet
// (the server says so too); a developer session is free to go anywhere.
const OV = () => (!VAL() && S.data && S.data.sitting_info) || null;
const ovLocked = (index) => { const ov = OV(); return !!ov && index > ov.frontier; };

function renderSitting() {
  const v = PROGRESS();
  const pick = $("patient-select").closest(".pick");
  $("counter").classList.toggle("sitting", !!(v && v.sitting));
  if (!v || !v.sitting) { pick.hidden = false; return false; }
  pick.hidden = true;
  const now = v.part.index;
  const steps = v.sitting.map((s, i) => {
    const state = s.done >= s.size ? "done" : i === now ? "now" : "todo";
    const name = s.practice ? "Practice" : !s.arm ? s.label
      : `${s.label.replace(/ of \d+$/, "")} · ${s.arm === "PA" ? "with the agent" : "on your own"}`;
    const sub = state === "done" ? "done"
      : state === "now" ? `half hour ${s.arm ? v.part.position : v.part.patient_half_hour} of ${s.size}`
      : `${s.size} half hour${s.size === 1 ? "" : "s"}`;
    // An Oracle check: a patient already reached opens again, to correct an answer.
    const open = OV() && s.first != null && i !== now && !ovLocked(s.first);
    return `${(!s.practice && s.arm && i > 1) || s.block_break ? '<span class="sit-break" title="a short break">break</span>' : ""}
      <div class="sit-step ${state}${open ? " open" : ""}" data-grow="${Math.max(3, s.size)}"${
        open ? ` data-patient="${s.first}" title="Open this patient again to change an answer"` : ""}>
        <span class="sit-name">${state === "done" ? "\u2713 " : ""}${esc(name)}</span>
        <span class="sit-bar"><i data-w="${Math.round(s.done / Math.max(1, s.size) * 100)}%"></i></span>
        <span class="sit-sub">${esc(sub)}</span></div>`;
  }).join("");
  $("counter").innerHTML = `<div class="sit" role="list" aria-label="Your progress through the sitting">${steps}</div>`;
  return true;
}

// --study: a badge for the part, and a screen at the start of each part.
function renderPartBadge() {
  const v = VAL();
  if (!v || !v.part) return;
  // The progress bar says which part this is; the badge would only repeat it.
  $("mode-badge").hidden = true;
}

function openPartIntro() {
  const v = VAL();
  if (!v || !v.part || !v.part.first) return;
  const key = `icu_gold_part_${S.data.operator}_${S.study ? S.study.name : ""}_${v.part.name}`;
  try { if (sessionStorage.getItem(key) === "1") return; } catch (e) { /* show it */ }
  const pt = v.part, n = `${pt.size} half hour${pt.size === 1 ? "" : "s"}`;
  const from = `${n} from ${pt.patients} patient${pt.patients === 1 ? "" : "s"}`;
  const breakFirst = pt.index > 1 ? "<p><b>Take a short break before you start.</b></p>" : "";
  const copy = v.practice
    ? { eyebrow: "Before the study", title: "Practice case · not scored",
        text: `<p>One practice patient, the same for every physician: ${n}. The first you answer
          on your own; beside the second you see the agent&rsquo;s assessment of it, as in the
          blocks that use it. One answer each.</p>
          <p>Nothing here is scored. Use it to get used to the screens: the timeline, the
          <i>View all vitals</i> and <i>View all labs</i> buttons, and the agent&rsquo;s panel.</p>`,
        start: "Start the practice case" }
    : pt.arm === "PA"
      ? { eyebrow: pt.label, title: "With the agent",
          text: `${breakFirst}<p>${from}. Beside each half hour you see the agent&rsquo;s assessment
            of it, made from the same record up to the same minute, with its reasoning. Use it as
            you see fit; the answer is yours.</p>`,
          start: `Start ${pt.label.replace(/ of \d+$/, "").toLowerCase()}` }
      : { eyebrow: pt.label, title: "On your own",
          text: `${breakFirst}<p>${from}. Answer each on your own; the agent&rsquo;s assessment is
            not shown in this block.</p>`,
          start: `Start ${pt.label.replace(/ of \d+$/, "").toLowerCase()}` };
  $("part-eyebrow").textContent = copy.eyebrow;
  $("part-title").textContent = copy.title;
  $("part-text").innerHTML = copy.text + `<p class="part-note">Half hours come in time order and
    cannot be reopened once saved. You see each patient&rsquo;s record only up to the end of the
    half hour you are assessing.</p>`;
  $("part-start").textContent = copy.start;
  $("part-start").onclick = () => {
    try { sessionStorage.setItem(key, "1"); } catch (e) { /* fine */ }
    $("part-dialog").close();
    if (S.bannerAfterIntro) { S.bannerAfterIntro = false; announcePatient(); }
  };
  if (!$("part-dialog").open) $("part-dialog").showModal();
}

function renderValidationHelp(arm = S.arm) {
  const how = {
    P: `<li>You assess each half hour on your own. No model output is shown in this
      session.</li>`,
    PA: `<li>Beside each half hour you see an AI agent&rsquo;s assessment of it, made from the
      same record up to the same minute, with its reasoning and every step it took. Use it
      as you see fit; the answer is yours.</li>
      <li>The agent could also read the bedside monitor minute by minute, which this
      timeline does not show; its explanation may cite it.</li>`,
  }[arm] || "";
  $("help-notes-main").innerHTML = `
    <li>You see the record <b>as it stood at the end of the half hour</b> &mdash; what had
      been charted and filed by then, and nothing after it. The discharge summary and
      the rest of the stay are not shown.</li>
    <li>Medication orders are under <b>Orders</b>. They carry a date but no time, so an
      order appears once its day is over &mdash; as for the agent.</li>
    ${how}
    <li>Half hours come in time order and cannot be reopened once saved: a later half
      hour would be hindsight for an earlier one.</li>
    <li>A reason is optional &mdash; one line if it helps.</li>`;
  $("help-answer").innerHTML = `<b>Answer</b> how the patient is changing over that half hour.`;
}

function showValidationDone() {
  $("workspace").hidden = true;
  $("synopsis").hidden = true;
  $("strip").hidden = true;
  $("counter").textContent = `${S.navigation.length} of ${S.navigation.length} half hours assessed`;
  $("patient-select").innerHTML = "<option>Physician validation</option>";
  $("patient-select").disabled = true;
  $("val-done-text").textContent = `${S.navigation.length} half hours${S.study
    ? " - the practice case and both blocks. The sitting is complete" : ""}.${S.inspect
    ? " Preview: nothing was saved." : " Your answers are saved."}`;
  $("val-done").hidden = false;
}

function renderValidation() {
  const box = $("val-panel");
  const v = VAL();
  if (v && v.step === "aided" && v.agent_missing) {
    box.innerHTML = `<div class="agent-panel val-agent"><p class="agent-head">The agent&rsquo;s
      assessment of this half hour <span>preview only</span></p><p class="ai-none">No agent run
      with the current status prompt exists for this half hour yet. In the study its assessment
      and reasoning appear here; run the study&rsquo;s <code>agent_jobs.sh</code> first.</p></div>`;
    box.hidden = false;
    return;
  }
  if (!v || v.step !== "aided" || !v.agent) { box.hidden = true; box.innerHTML = ""; return; }
  const agent = v.agent;
  const overall = agent.patient_status || {};
  const domains = agent.domain_status || {};
  const abstained = overall.label === "insufficient_data";
  const read = [["Evidence it rests on", agent.key_evidence],
                ["Clinical picture", agent.clinical_picture],
                ["What would change it", agent.what_would_change_this],
                ["Most informative gap", agent.most_informative_missing_data],
                ["Uncertainty", agent.uncertainty]].filter(([, x]) => x);
  box.innerHTML = `
    <div class="agent-panel val-agent">
      <p class="agent-head">The agent&rsquo;s assessment of this half hour
        <span>made from the same record, up to the same minute &mdash; it could also read the
          bedside monitor minute by minute. ${String((agent.prompt_version || "")).match(/^status-v[1-8]-/)
          ? `Older runs write times as minutes after ICU admission: +${esc(S.data.window.end_min)} is ${
            hhmm(S.data.window.end_min)} on the timeline.`
          : "Its times are hours:minutes after ICU admission, as on the timeline."}</span></p>
      <ul class="ai-domain-list"><li class="ai-overall-first"><div class="dhead">
          <span class="dom">Overall</span>${statusChip(overall.label)}</div>
        <p class="why">${esc(overall.rationale || "")}</p>
        ${abstained ? `<p class="ai-none">The agent did not commit to a direction here (an
          earlier version of its instructions allowed that). Your answer still has to.</p>` : ""}
      </li></ul>
      ${timeCriticalHtml(agent.time_critical, agent.recommended_actions)}
      ${read.length ? `<dl class="dev-read val-read">${read.map(([k, x]) =>
        `<dt>${esc(k)}</dt><dd>${esc(x)}</dd>`).join("")}</dl>` : ""}
      <details class="val-systems"><summary>By system</summary>
        <ul class="ai-domain-list">${(S.data.domains || []).filter((d) => domains[d.key]).map((d) =>
          `<li><div class="dhead"><span class="dom">${esc(d.label)}</span>
             ${statusChip(domains[d.key].label)}</div>
           <p class="why">${esc(domains[d.key].rationale || "")}</p></li>`).join("")}</ul>
      </details>
      ${(agent.acute_problems || []).length ? `<details class="val-systems">
        <summary>Acute problems it listed (${agent.acute_problems.length})</summary>
        ${problemList(agent.acute_problems, agent.acute_problems_assessable, "It")}</details>` : ""}
      <button type="button" class="secondary agent-open" id="val-trace">How it got there
        &mdash; every step it took &rarr;</button>
    </div>`;
  $("val-trace").addEventListener("click", openValidationTrace);
  box.hidden = false;
}

function openValidationTrace() {
  const agent = (VAL() || {}).agent;
  if (!agent) return;
  S.traceOpened = true;
  document.querySelector("#dev-dialog h2").textContent = "How the agent reached its assessment";
  $("dev-body").innerHTML = `<p class="dev-warn">Every step the agent took for this half
      hour: what it asked for, what the record returned, and its reasoning. It read the
      record only up to the end of the half hour.</p>
    ${devConversation(agent.conversation || [])}`;
  $("dev-dialog").showModal();
}


// ---------------------------------------------------------------------------
// developer view: the blinded agent's answer, and how it got there
//
// Kept out of the review surface on purpose. The console's whole design is
// that the clinician reads the record and commits before seeing any model
// output; this panel breaks that, so it lives behind a flag, behind a dialog,
// and every review saved while it was open is stamped.
// ---------------------------------------------------------------------------
const DEV_KEY = () => `${S.data.patient.alias}/${S.data.window.window_id}`;

// Who closed an agent run (status-v20): the agent itself, or the forced close at one of the two limits.
function closedBy(agent) {
  if (agent.forced_finish === "tool_call_limit") return "the tool-call limit";
  if (agent.forced_finish === "step_limit" || !agent.finished_by_agent) return "the step limit";
  return "the agent";
}

function devFact(label, value, tone) {
  return `<span class="dev-fact ${tone || ""}">${esc(label)} <b>${esc(value)}</b></span>`;
}

function devVerdict(agent) {
  const mine = S.review ? S.review.patient_status : {};
  const oracle = (S.mode === "assisted" || S.show.oracle) && S.data.oracle ? S.data.oracle : null;
  const overall = agent.patient_status || {};
  const agree = mine.label && overall.label === mine.label;
  const rows = (S.data.domains || []).map((d) => {
    const a = (agent.domain_status || {})[d.key] || {};
    return `<tr><td class="dom">${esc(d.label)}</td>
      <td>${statusChip(a.label)}<span class="why">${esc(a.rationale || "")}</span></td>
      <td><span class="dev-same">&mdash;</span></td>
      ${oracle ? `<td>${statusChip(((oracle.domain_status || {})[d.key] || {}).label)}</td>` : ""}
      <td></td></tr>`;
  }).join("");
  return `<table class="dev-verdict">
    <tr><th></th><th>agent &mdash; past only</th><th>you</th>
      ${oracle ? "<th>oracle</th>" : ""}<th></th></tr>
    <tr class="overall"><td class="dom">Overall</td>
      <td>${statusChip(overall.label)}<span class="why">${esc(overall.rationale || "")}</span></td>
      <td>${mine.label ? statusChip(mine.label) : '<span class="dev-same">not answered yet</span>'}</td>
      ${oracle ? `<td>${statusChip((oracle.patient_status || {}).label)}</td>` : ""}
      <td>${!mine.label ? "" : agree ? '<span class="dev-same">agree</span>'
                                     : '<span class="dev-diff">differs</span>'}</td></tr>
    ${rows}
  </table>`;
}

function devConversation(steps) {
  return `<ol class="dev-steps">` + steps.map((step) => {
    const reasoning = (step.reasoning || []).length
      ? `<details><summary>reasoning${step.seconds ? ` · ${step.seconds}s` : ""}${
          step.reasoning_tokens ? ` · ${step.reasoning_tokens.toLocaleString()} tokens` : ""
        }</summary><div class="dev-pre"><pre>${esc(step.reasoning.join("\n\n"))}</pre></div></details>`
      : "";
    if (step.kind === "call") {
      return `<li class="dev-step is-agent"><div class="dev-role">
          <span class="n">${String(step.n).padStart(2, "0")}</span><span>agent</span>
          <span class="tool">calls ${esc(step.tool)}</span></div>
        ${step.said ? `<p class="dev-said">${esc(step.said)}</p>` : ""}
        ${reasoning}
        <details><summary>arguments</summary><div class="dev-pre"><pre>${
          esc(step.arguments || "")}</pre></div></details></li>`;
    }
    if (step.kind === "result") {
      return `<li class="dev-step"><div class="dev-role"><span class="n">&nbsp;&nbsp;</span>
          <span>${esc(step.tool)} returned</span>
          <span class="n">${(step.text || "").length.toLocaleString()} characters</span></div>
        <details><summary>what the agent read</summary><div class="dev-pre"><pre>${
          esc(step.text)}</pre></div></details></li>`;
    }
    if (step.kind === "says") {
      return `<li class="dev-step is-agent"><div class="dev-role">
          <span class="n">${String(step.n).padStart(2, "0")}</span>
          <span>agent speaks</span></div>${reasoning}
        <p class="dev-said quote">${esc(step.said)}</p></li>`;
    }
    if (step.kind === "handover") {
      return `<li class="dev-step"><div class="dev-role"><span class="n">&nbsp;&nbsp;</span>
          <span>the handover</span>
          <span class="n">${(step.text || "").length.toLocaleString()} characters</span></div>
        <details><summary>what the agent started with</summary><div class="dev-pre"><pre>${
          esc(step.text)}</pre></div></details></li>`;
    }
    return `<li class="dev-step is-person"><div class="dev-role">
        <span class="n">&nbsp;&nbsp;</span><span>to the agent</span></div>
      <p class="dev-said quote">${esc(step.text)}</p></li>`;
  }).join("") + `</ol>`;
}

const SWITCH_STORE = "icu_gold_developer_switches";
const GLYPH = { improving: "\u2191", stable: "\u2192", deteriorating: "\u2193",
                insufficient_data: "?" };
const WORD = { improving: "Improving", stable: "Stable", deteriorating: "Deteriorating",
               insufficient_data: "Cannot assess" };

// Hindsight on screen? Always in a review session; in a developer session only
// while the Hindsight labels switch is on.
// An Oracle check is read in hindsight by design, so its stay card and turning points
// stay on for a developer too; there the switch adds only the Oracle's labels.
function showHindsight() {
  if (S.validation) return false;
  return !S.developer || S.oracleCheck || S.show.oracle || S.mode === "assisted";
}

function noteShown() {
  for (const which of ["oracle", "agent", "ml", "phys", "tool"]) {
    if (S.show[which]) S.shown[which].add(DEV_KEY());
  }
}

function renderSwitches() {
  if (!S.developer) return;
  for (const which of ["oracle", "agent", "ml", "phys", "tool"]) {
    const el = $(`sw-${which}`);
    el.setAttribute("aria-checked", String(S.show[which]));
    el.classList.toggle("on", S.show[which]);
  }
  const locked = S.mode === "assisted";
  $("sw-oracle").disabled = locked;
  if (locked) $("sw-oracle").title = "Assisted mode always shows the hindsight label";
}

function setSwitch(which, on) {
  S.show[which] = on;
  if (on) S.shown[which].add(DEV_KEY());
  try { localStorage.setItem(SWITCH_STORE, JSON.stringify(S.show)); } catch (e) { /* fine */ }
  renderSwitches();
  renderSynopsis();
  renderStrip();
  renderAiPanel();
  renderAgentPanel();
  renderMlPanel();
  renderPhysPanel();
  renderToolPanel();
  renderRefDivider();
  renderDeveloper();
  renderLadder();
}

// The developer lines under a ladder row (2026-10-05): "Patient status"
// with one bubble per switch - Oracle, agent, vitals model, in that order - and
// "Time-critical intervention?" with the Oracle's and the agent's yes/no. A
// bubble's fill is its answer (red deteriorating / yes, grey stable / no, green
// improving), the same for every source; the name inside says whose it is. A
// switch that is on but has nothing for this half hour shows a dashed "—", so
// the columns line up down the stay. Direction as glyph AND word, so the
// ladder reads in greyscale and to anyone who does not separate red from green.
function ladderMarks(windowId) {
  if (!S.developer || !S.data.ladder_labels) return "";
  const lab = S.data.ladder_labels[windowId];
  if (!lab || !(S.show.oracle || S.show.agent || S.show.ml || S.show.phys)) return "";
  const agentOk = !S.latestOnly || lab.agent_current;
  const oracle = S.show.oracle ? lab.oracle : null;
  const agent = S.show.agent && agentOk ? lab.agent : null;
  const none = (who, title) =>
    `<span class="mb is-none" title="${esc(title)}"><b>${who}</b>—</span>`;
  const status = (who, label, title) => label
    ? `<span class="mb is-${esc(label)}" title="${esc(title)}: ${esc(WORD[label] || label)}">
        <b>${who}</b>${GLYPH[label] || ""} ${esc(WORD[label] || label)}</span>`
    : none(who, `${title}: none for this half hour`);
  const pair = (a, b, what) => a && b
    ? agreeMark(a === b, `${what}: Oracle ${a}, agent ${b}`)
    : '<span class="lagree" aria-hidden="true"></span>';
  let first = "";
  if (S.show.oracle) first += status("Oracle", oracle, "Hindsight label");
  if (S.show.agent) first += status("Agent", agent, "Agent assessment");
  if (S.show.oracle && S.show.agent) first += pair(oracle, agent, "Patient status");
  if (S.show.ml) first += lab.ml ? mlMark(lab.ml)
    : none("Vitals", "Vitals model: no reading").replace('class="mb ', 'class="mb vit ');
  // Physician answers (Oracle check): one bubble per physician, then agree/differ with the Oracle
  if (S.show.phys) {
    const phys = Object.entries(lab.phys || {});
    if (!phys.length) first += none("Physicians", "No physician answered this half hour");
    for (const [op, label] of phys) {
      first += status(op, label, `Physician ${op}`);
      if (S.show.oracle && oracle && label) {
        first += agreeMark(label === oracle, `Patient status: Oracle ${oracle}, ${op} ${label}`);
      }
    }
  }
  let second = "";
  if ((S.show.oracle || S.show.agent) && runHasTimeCritical()) {
    const yn = (who, v, title) => v
      ? `<span class="mb tc-${esc(v)}" title="${esc(title)}: ${v}"><b>${who}</b>${v === "yes" ? "Yes" : "No"}</span>`
      : none(who, `${title}: not available (no section 1C for this half hour)`);
    const ot = S.show.oracle ? lab.oracle_tc : null;
    const at = S.show.agent && agentOk ? lab.agent_tc : null;
    if (S.show.oracle) second += yn("Oracle", ot, "Oracle, time-critical intervention");
    if (S.show.agent) second += yn("Agent", at, "Agent, time-critical intervention");
    if (S.show.oracle && S.show.agent) second += pair(ot, at, "Time-critical intervention");
  }
  return `<div class="mline"><span class="mlabel">Patient status</span>${first}</div>`
    + (second ? `<div class="mline"><span class="mlabel">Time-critical intervention?</span>${second}</div>` : "");
}

// Older runs answer no section 1C at all; then the second line would be a
// column of dashes, so it is left out for the whole stay.
// Since status-v16 / Oracle v7 (2026-11-19) the B.Sc. asks 1A and 1B only; 1C/1D is shown nowhere unless the
// session itself asks the question (--time-critical); taken out of the console on 2026-11-20.
function runHasTimeCritical() {
  if (!S.askTc) return false;
  const labels = S.data.ladder_labels || {};
  if (S.data.__tc == null) {
    S.data.__tc = Object.values(labels).some((l) => l.oracle_tc || l.agent_tc);
  }
  return S.data.__tc;
}

function agreeMark(agree, title) {
  return `<span class="lagree ${agree ? "is-agree" : "is-differ"}" title="${esc(title)}">${
    agree ? "✓ agree" : "≠ differ"}</span>`;
}

// The model's argmax is "stable" almost everywhere; its ranking is what carries
// information. So the ladder shows p(deteriorating) beside the label, and for the
// older per-domain models as four tiny bars - read down the ladder, they rise
// before the Oracle's deteriorations.
const ML_ORDER = ["hemodynamic", "respiratory", "renal_metabolic", "neurological"];
const ML_SHORT = { hemodynamic: "Haemo", respiratory: "Resp", renal_metabolic: "Renal",
                   neurological: "Neuro" };
function mlMark(ml) {
  // The overall model: one call, one bubble, like the Oracle's and the agent's.
  if (ml.overall) {
    const v = ml.overall;
    return `<span class="mb vit is-${v.label}" title="Vitals model: ${esc(WORD[v.label])} (p↓ ${v.p_det.toFixed(2)})">
      <b>Vitals</b>${GLYPH[v.label] || ""} ${esc(WORD[v.label])} <i class="mp">${Math.round(v.p_det * 100)}%</i></span>`;
  }
  const bars = ML_ORDER.map((d) => {
    const v = ml[d] ? ml[d].p_det : null;
    const h = v == null ? 0 : Math.max(12, Math.round(v * 100));
    return `<span class="b${v == null ? " none" : ""}"><i data-h="${h}%"></i></span>`;
  }).join("");
  const worse = ML_ORDER.some((d) => ml[d] && ml[d].label === "deteriorating");
  const title = ML_ORDER.map((d) => ml[d]
    ? `${ML_SHORT[d]} ${WORD[ml[d].label]} (p↓ ${ml[d].p_det.toFixed(2)})`
    : `${ML_SHORT[d]} —`).join(" · ");
  return `<span class="mb bars is-${worse ? "deteriorating" : "stable"}" title="Vitals model: ${esc(title)}">
    <b>Vitals</b><span class="mlbars" aria-hidden="true">${bars}</span></span>`;
}

// Why the model leaned the way it did: the strongest signals by contribution to
// the log-odds of deteriorating vs stable, summed per vital sign (notebook §8,
// from the fold that never saw this patient). Red pushes toward deteriorating,
// green away from it; the bar length is relative to the strongest one shown.
function mlWhy(why) {
  if (!why || !why.signals || !why.signals.length) return "";
  const top = Math.max(...why.signals.map((x) => Math.abs(x.contribution))) || 1;
  const rows = why.signals.map((x) => {
    const toward = x.contribution > 0;
    const w = Math.max(4, Math.round(Math.abs(x.contribution) / top * 100));
    const value = x.value == null ? "" : ` = ${x.value}`;
    return `<li class="${toward ? "to-det" : "to-stable"}">
      <span class="why-bar"><i data-w="${w}%"></i></span>
      <span class="why-sig">${toward ? "\u2191" : "\u2193"} ${esc(x.signal)}</span>
      <span class="why-feat">${esc(x.feature)}${esc(value)}</span></li>`;
  }).join("");
  return `<details class="ml-why"><summary>why &middot; what pushed it toward or away from
    deteriorating</summary><ul>${rows}</ul>
    <p class="why-note">Contributions to the log-odds of deteriorating vs stable
      (${esc(why.total > 0 ? "+" : "")}${esc(why.total)} in total, from a baseline of
      ${esc(why.bias)}), summed per vital sign; the model that made them never saw
      this patient.</p></details>`;
}

// The divider above the reference panels shows only when one of them does.
function renderRefDivider() {
  $("ref-divider").hidden = ["agent-panel", "ml-panel", "phys-panel", "tool-panel", "ai-panel"]
    .every((id) => $(id).hidden);
}

// Whether the physician saw the Oracle's label as a suggestion (2026-12-16): a --blind half hour showed
// only the records, key findings and arguments; other views (evidence, raw) never preselect a label.
function physShown(a) {
  if (a.blind) {
    const why = a.blind_why === "random" ? " (drawn at random)" : a.blind_why === "disputed"
      ? " (Oracle and second model disagreed)" : a.blind_why === "decoy" ? " (decoy)" : "";
    return `<strong>No suggestion shown${why}:</strong> records, key findings and arguments only.`;
  }
  if (a.view && a.view !== "suggestion" && a.view !== "crossover") return `<strong>No suggestion shown</strong> (view ${esc(a.view)}).`;
  return `<strong>Suggestion shown:</strong> ${a.changed_from_suggestion ? "changed the Oracle's label." : "kept the Oracle's label."}`;
}

// Developer, Oracle check: what each physician answered for this half hour, beside the
// Oracle's label (2026-11-19).
function renderPhysPanel() {
  const box = $("phys-panel");
  if (!box) return;
  if (!S.developer || !S.show.phys || !S.data || !S.data.physicians) { box.hidden = true; return; }
  const oracle = ((S.data.oracle || {}).patient_status || {}).label
    || ((S.data.ladder_labels || {})[S.data.window.window_id] || {}).oracle;
  const answers = Object.entries(S.data.physicians);
  const head = `<p class="agent-head phys-head">Physician answers
      <span>Oracle: ${oracle ? `${statusChip(oracle)}` : "no label"}</span></p>`;
  if (!answers.length) {
    box.innerHTML = head + '<p class="ai-none">No physician has answered this half hour yet.</p>';
    box.hidden = false;
    return;
  }
  box.innerHTML = head + `<ul class="phys-list">${answers.map(([op, a]) => `<li>
      <div class="dhead"><span class="dom">${esc(op)}${a.practice ? " (practice)" : ""}</span>
        ${statusChip(a.label)}
        ${oracle && a.label ? agreeMark(a.label === oracle, `Oracle ${oracle}, ${op} ${a.label}`) : ""}</div>
      <p class="ai-prob-why">${physShown(a)}
        ${a.minutes != null ? ` ${esc(a.minutes)} min on this half hour.` : ""}</p>
      ${a.rationale ? `<p class="phys-why">&ldquo;${esc(a.rationale)}&rdquo;</p>`
        : '<p class="ai-none">No reason given.</p>'}</li>`).join("")}</ul>`;
  box.hidden = false;
}

// Developer: the DeteriorationModel tool's text in the refit variants A-F (2026-12-01), written by
// lightgbm_deterioration_model/Tool_Output_Variants.ipynb. Shows what Agent B would read, not the Oracle's label.
function toolText(text) {
  return esc(text).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/\*(.+?)\*/g, "<i>$1</i>");
}

function renderToolPanel() {
  const box = $("tool-panel");
  if (!box) return;
  if (!S.developer || !S.show.tool || !S.data) { box.hidden = true; return; }
  const tv = S.data.tool_variants, meta = S.data.tool_variants_meta || {};
  const head = `<p class="agent-head tool-head">DeteriorationModel &middot; what Agent B would read, by refit variant
      <span>preview, ${esc(meta.train_patients || "")} training patients; not the model of record</span></p>`;
  if (!tv) {
    const why = (meta.unmonitored || []).includes(S.data.tool_variants_key)
      ? "fewer than 15 of its 30 minutes hold a monitor value, so the model does not score it"
      : "the notebook scored only the validation set (official_v1_val), all 200 patients";
    box.innerHTML = head + `<p class="ai-none">No preview for this half hour: ${why}.</p>`;
    box.hidden = false;
    return;
  }
  const n = tv.numbers || {};
  const pct = (a) => (a || []).map((x) => x.toFixed(2)).join(" / ");
  box.innerHTML = head + `
    <p class="tool-nums">P(det / stable / improving): weighted ${pct(n.weighted)} &middot; corrected ${pct(n.corrected)}
      &middot; calibrated ${pct(n.calibrated)} &middot; call (b) <b>${esc(n.call_b || "")}</b> &middot; call (threshold
      ${meta.threshold_calibrated != null ? meta.threshold_calibrated.toFixed(2) : ""}) <b>${esc(n.call_threshold || "")}</b></p>
    <div class="tool-grid">${tv.variants.map((v) => `
      <section class="tool-card"><p class="tool-title"><span class="tool-key">${esc(v.key)}</span> ${esc(v.title)}</p>
        <p class="tool-explain">${esc(v.explain)}</p>
        <div class="tool-text">${toolText(v.text)}</div></section>`).join("")}</div>`;
  box.hidden = false;
}

function renderMlPanel() {
  const box = $("ml-panel");
  if (!S.developer || !S.show.ml) { box.hidden = true; return; }
  const ml = S.data.ml, meta = S.data.ml_meta || {};
  if (!ml) {
    box.innerHTML = `<p class="agent-head ml-head">ML vitals model
      <span>no prediction for this window</span></p>
      <p class="ai-none">${meta.available
        ? "The model scored only the monitored span of this stay; this half hour lies outside it."
        : "No LightGBM predictions exist for this run's patients."}</p>`;
    box.hidden = false;
    return;
  }
  const scores = meta.scores || {};
  const targets = [{ key: "overall", label: "Overall" }, ...(S.data.domains || [])];
  const rows = targets.map((d) => {
    const v = ml.domains[d.key];
    if (!v) return "";
    const sc = scores[d.key] || {};
    const skill = sc.det_auroc_within == null ? ""
      : `<span class="ml-skill">skill at spotting deterioration: within-patient AUROC
          ${sc.det_auroc_within.toFixed(2)}${sc.det_patients ? ` over ${sc.det_patients} patients` : ""}</span>`;
    const pct = (x) => `${Math.round(x * 100)}%`;
    return `<li><div class="dhead"><span class="dom">${esc(d.label)}</span>
        ${statusChip(v.label)}</div>
      <div class="ml-probs" role="img" aria-label="deteriorating ${pct(v.p.det)}, stable ${pct(v.p.stable)}, improving ${pct(v.p.imp)}">
        <span class="seg det" data-grow="${v.p.det}"></span><span class="seg stable" data-grow="${v.p.stable}"></span><span class="seg imp" data-grow="${v.p.imp}"></span></div>
      <p class="ml-nums"><span class="d">\u2193 ${pct(v.p.det)}</span> ·
        <span>\u2192 ${pct(v.p.stable)}</span> · <span class="i">\u2191 ${pct(v.p.imp)}</span></p>
      ${mlWhy(v.why)}
      ${skill}</li>`;
  }).join("");
  box.innerHTML = `
    <p class="agent-head ml-head">ML vitals model &middot; LightGBM, never saw this patient
      <span>monitored physiology up to minute ${esc(ml.end_min)}; trained on the Oracle's
        labels for the other ${meta.patients_in_model ? meta.patients_in_model - 1 : ""} patients</span></p>
    <ul class="ai-domain-list">${rows}</ul>
    <p class="agent-facts">${ml.domains.overall
        ? "Trained on the Oracle's overall label, the question you are asked."
        : "No overall label: this is the per-domain model, one prediction per system."}
      ${ml.monitor_in_window ? "" : "<b>The monitor was offline in this window</b> &mdash; the pattern the model is known to over-read as deterioration."}
      Its most likely class is almost always <i>stable</i>; the ↓ probability is the
      informative part. Leave-one-patient-out, ${esc(meta.patients_in_model || "")} stays.</p>`;
  box.hidden = false;
}

// One 1B problem list, the agent's or the Oracle's, in the same shape.
function problemList(problems, assessable, who) {
  if (assessable === false) {
    return `<p class="ai-none">${esc(who)} judged the problems unassessable here.</p>`;
  }
  if (!problems || !problems.length) {
    return `<p class="ai-none">${esc(who)} listed none for this window.</p>`;
  }
  return problems.map((pr) => `<div class="ai-prob">
      <div class="ai-prob-head"><span class="ai-prob-name">${esc(pr.problem_name)}</span>
        ${pr.change ? `<span class="ai-prob-change">${esc(pr.change)}</span>` : ""}
        ${pr.state ? `<span class="ai-prob-change">${esc(pr.state)}</span>` : ""}</div>
      <p class="ai-prob-why">${esc(pr.rationale || "")}</p></div>`).join("");
}

function renderAgentPanel() {
  const box = $("agent-panel");
  if (!S.developer || !S.show.agent) { box.hidden = true; return; }
  const agent = S.data.agent;
  if (agent && !agentShown(agent)) {
    box.innerHTML = `<p class="agent-head">Agent assessment
      <span>hidden by Latest only</span></p>
      <p class="ai-none">A blinded run exists for this window, but from an earlier status
      prompt (${esc(agent.prompt_version || "unversioned")}); the current one is
      ${esc((S.currentSpec || {}).agent_prompt || "unknown")}.</p>`;
    box.hidden = false;
    return;
  }
  if (!agent) {
    box.innerHTML = `<p class="agent-head">Agent assessment
      <span>no blinded run exists for this window</span></p>
      <p class="ai-none">That is an absence of a run, not an agent that found nothing.
      Run <code>run_mimic.py --framing status --cutoff ${esc(S.data.window.end_min)}</code>
      on this stay to make one.</p>`;
    box.hidden = false;
    return;
  }
  const domains = agent.domain_status || {};
  const overall = agent.patient_status || {};
  const b = agent.boundary, u = agent.usage;
  box.innerHTML = `
    <p class="agent-head">Agent assessment &middot; past only
      <span>the record as it stood at minute ${esc(agent.window_end_min)}, nothing after it</span></p>
    <ul class="ai-domain-list"><li class="ai-overall-first"><div class="dhead">
        <span class="dom">Overall</span>${statusChip(overall.label)}</div>
        <p class="why">${esc(overall.rationale || "")}</p></li>${(S.data.domains || []).filter((d) => domains[d.key]).map((d) =>
      `<li><div class="dhead"><span class="dom">${esc(d.label)}</span>
         ${statusChip(domains[d.key].label)}</div>
       <p class="why">${esc(domains[d.key].rationale || "")}</p></li>`).join("")}</ul>

    <p class="ai-sub">Acute problems it listed
      ${(agent.acute_problems || []).length ? `(${agent.acute_problems.length})` : ""}</p>
    ${problemList(agent.acute_problems, agent.acute_problems_assessable, "It")}
    ${timeCriticalHtml(agent.time_critical, agent.recommended_actions)}
    <p class="agent-facts">${esc(agent.model || "")} &middot; status prompt
      ${esc(agent.prompt_version || "unversioned")}${agent.current_prompt ? " (current)"
        : " <b>(earlier prompt)</b>"} &middot;
      ${b.violations} boundary violations &middot; latest minute
      ${esc(b.max_offset_served)} &middot; ${agent.tools.length} tool calls &middot;
      ${Math.floor(u.seconds / 60)}m ${u.seconds % 60}s &middot; closed by ${esc(closedBy(agent))}</p>
    <button type="button" class="secondary agent-open" id="agent-open">Full conversation
      &rarr;</button>`;
  $("agent-open").addEventListener("click", openDeveloper);
  box.hidden = false;
}

function openDeveloper() {
  if (!S.show.agent) setSwitch("agent", true);
  S.shown.agent.add(DEV_KEY());
  renderDeveloper();   // the "you" column is whatever is ticked right now
  $("dev-dialog").showModal();
}

function renderDeveloper() {
  if (!S.developer) return;
  const agent = S.data.agent;
  const box = $("dev-body");
  if (!agent) {
    box.innerHTML = `<p class="dev-none">No blinded agent run exists for
      ${esc(S.data.patient.alias)} ${esc(S.data.window.window_id)}. That is an absence of a
      run, not an agent that found nothing &mdash; the two are different, and only the
      first is fixed by running <code>run_mimic.py --framing status --cutoff
      ${esc(S.data.window.end_min)}</code> on this stay.</p>`;
    return;
  }
  const b = agent.boundary, u = agent.usage;
  box.innerHTML = `
    <p class="dev-warn"><b>Not part of the review.</b> This is the MIRA agent's answer for
      the same half hour, produced from the record as it stood at minute
      ${esc(agent.window_end_min)} with nothing after it. A review saved with this switch
      on is stamped <code>agent_assessment_shown</code> and goes to the developer file,
      never the independent set.</p>

    <p class="dev-h">The verdict</p>
    ${devVerdict(agent)}

    <p class="dev-h">Acute problems (section 1B)</p>
    <div class="dev-problems">
      <div><p class="dev-sub">Agent &mdash; past only</p>
        ${problemList(agent.acute_problems, agent.acute_problems_assessable, "The agent")}</div>
      ${(S.mode === "assisted" || S.show.oracle) && S.data.oracle ? `<div><p class="dev-sub">Oracle
        &mdash; whole stay</p>${problemList(S.data.oracle.acute_problems,
        S.data.oracle.acute_problems_assessable, "The Oracle")}</div>` : ""}
    </div>

    ${S.askTc && (agent.time_critical || (S.data.oracle && S.data.oracle.time_critical)) ? `<p class="dev-h">Time-critical
      intervention (sections 1C and 1D)</p>
    <div class="dev-problems">
      <div><p class="dev-sub">Agent &mdash; past only</p>${agent.time_critical
        ? timeCriticalHtml(agent.time_critical, agent.recommended_actions)
        : '<p class="ai-none">This run predates the question.</p>'}</div>
      ${(S.mode === "assisted" || S.show.oracle) && S.data.oracle ? `<div><p class="dev-sub">Oracle
        &mdash; whole stay</p>${S.data.oracle.time_critical
        ? timeCriticalHtml(S.data.oracle.time_critical, S.data.oracle.recommended_actions)
        : '<p class="ai-none">This label predates the question.</p>'}</div>` : ""}
    </div>` : ""}

    <p class="dev-h">What it made of the window</p>
    <dl class="dev-read">
      <dt>Clinical picture</dt><dd>${esc(agent.clinical_picture)}</dd>
      <dt>Evidence it rests on</dt><dd>${esc(agent.key_evidence)}</dd>
      <dt>What would change it</dt><dd>${esc(agent.what_would_change_this)}</dd>
      <dt>Most informative gap</dt><dd>${esc(agent.most_informative_missing_data)}</dd>
      <dt>Uncertainty</dt><dd>${esc(agent.uncertainty)}</dd>
    </dl>

    <p class="dev-h">How the run held</p>
    <div class="dev-facts">
      ${devFact("boundary violations", b.violations, b.violations ? "bad" : "ok")}
      ${devFact("latest minute served", b.max_offset_served)}
      ${devFact("reads", b.accesses)}
      ${devFact("withheld as filed late", b.late_entries)}
      ${devFact("grace", `${b.grace_minutes} min`)}
      ${devFact("tool calls", agent.tools.length)}
      ${devFact("model calls", u.calls)}
      ${devFact("tokens in", u.input.toLocaleString())}
      ${devFact("reasoning tokens", u.reasoning.toLocaleString())}
      ${devFact("model time", `${Math.round(u.seconds / 60)}m ${u.seconds % 60}s`)}
      ${devFact("closed by", closedBy(agent))}
    </div>

    <p class="dev-h">The assessment, step by step</p>
    ${devConversation(agent.conversation || [])}`;
}

// ---------------------------------------------------------------------------
// what the model said: read-only, reasoning first, evidence folded away
// ---------------------------------------------------------------------------
// Section 1C/1D (time-critical intervention, recommended actions): status prompt v10 for
// the agent, Oracle prompt v8+ (the actions variant). Earlier runs carry neither and show
// nothing here rather than an empty "no".
function timeCriticalHtml(tc, actions) {
  if (!S.askTc || !tc || !tc.label) return "";
  const yes = tc.label === "yes";
  const list = (actions || []).slice().sort((a, b) => (a.rank || 0) - (b.rank || 0));
  return `<div class="tc-block"><p class="ai-sub">Time-critical intervention
      <span class="tc-chip ${yes ? "is-yes" : "is-no"}">${yes ? "Yes" : "No"}</span></p>
    <p class="ai-prob-why">${esc(tc.rationale || "")}</p>
    ${yes && list.length ? `<ol class="tc-actions">${list.map((a) => `<li>
        <span class="ai-prob-name">${esc(a.action || "")}</span>${a.already_started
          ? ' <span class="ai-prob-change">already running</span>' : ""}
        <p class="ai-prob-why">${esc(a.justification || "")}</p></li>`).join("")}</ol>` : ""}</div>`;
}

function statusChip(label) {
  const text = { improving: "Improving", stable: "Stable",
                 deteriorating: "Deteriorating", insufficient_data: "Cannot assess" };
  return `<span class="dom-chip is-${esc(label || "none")}">${esc(text[label] || "\u2014")}</span>`;
}

// One cited record, rendered as what it actually is. A citation list of
// "Physician 11:55" tells the reader nothing: the point of opening it is to see
// the value or the sentence the model leaned on.
function evidenceLine(id, later, word = "hindsight") {
  const r = S.data.records.find((x) => x.id === id);
  if (!r) return `<li class="ev missing">${esc(id)} — not in this payload</li>`;
  const when = r.t == null ? "undated" : hhmm(r.t);
  const tag = later ? `<span class="ev-tag">${esc(word)}</span>` : "";
  if (r.type === "note") {
    const body = String(r.text || "").replace(/\s+/g, " ").trim();
    return `<li class="ev"><span class="ev-when">${when}</span>
      <span class="ev-what">${esc(r.name)}${r.description ? " · " + esc(r.description) : ""} ${tag}</span>
      <span class="ev-text">${noteText(body.slice(0, 400))}${body.length > 400 ? "…" : ""}</span>
      <button type="button" class="ev-goto" data-find="${esc(id)}">show in timeline</button></li>`;
  }
  const name = String(r.name || "").replace(/^(IN|OUT|PROC|CULTURE) /, "");
  const value = r.value == null ? "" : `${r.value}${r.unit ? " " + r.unit : ""}`;
  return `<li class="ev"><span class="ev-when">${when}</span>
    <span class="ev-what">${esc(name)}</span>
    <span class="ev-val">${esc(value)} ${tag}</span>
    <button type="button" class="ev-goto" data-find="${esc(id)}">${inChart(r) ? "show in chart"
      : "show in timeline"}</button></li>`;
}

function evidenceBlock(key, label) {
  const known = label.available_evidence_ids || [];
  const later = label.hindsight_or_unknown_availability_ids || [];
  const total = known.length + later.length;
  if (!total) return "";
  const open = S.openEvidence.has(key);
  const lines = open
    ? `<ul class="ev-list">${known.map((i) => evidenceLine(i, false)).join("")}
        ${later.map((i) => evidenceLine(i, true)).join("")}</ul>`
    : "";
  return `<div class="ev-wrap"><button type="button" class="ev-toggle${open ? " on" : ""}"
      data-evidence="${esc(key)}">${open ? "Hide" : "Show"} the ${total} record${total === 1 ? "" : "s"}
      it cited${later.length ? ` · ${later.length} hindsight` : ""}</button>${lines}</div>`;
}

function renderAiPanel() {
  const box = $("ai-panel");
  const wanted = S.data.mode === "assisted" || (S.developer && S.show.oracle);
  const oracle = wanted ? S.data.oracle : null;
  $("ai-panel-head").innerHTML = S.developer
    ? `Hindsight label &middot; the Oracle, whole stay in view
       <span>read-only &middot; written knowing how the stay ended</span>`
    : `What the model said about this half hour
       <span>read-only &middot; your answers below are recorded separately</span>`;
  if (wanted && !oracle) {
    $("ai-domain-list").innerHTML = "";
    $("ai-problems").innerHTML = `<p class="ai-none">The Oracle did not label this
      window.</p>`;
    box.hidden = false;
    return;
  }
  if (!oracle) { box.hidden = true; return; }
  const domains = oracle.domain_status || {};
  // Two lines per domain, not three columns: in a 470px pane the rationale had
  // ~190px and was unreadable. Name and chip on top, the reasoning across the
  // full width beneath it.
  const overallHtml = oracle.patient_status ? `<li class="ai-overall-first">
      <div class="dhead"><span class="dom">Overall</span>
        ${statusChip(oracle.patient_status.label)}</div>
      <p class="why">${esc(oracle.patient_status.rationale || "")}</p>
      ${evidenceBlock("status", oracle.patient_status)}</li>` : "";
  $("ai-domain-list").innerHTML = overallHtml + (S.data.domains || [])
    .filter((d) => domains[d.key])
    .map((d) => `<li><div class="dhead"><span class="dom">${esc(d.label)}</span>
        ${statusChip(domains[d.key].label)}</div>
      <p class="why">${esc(domains[d.key].rationale || "")}</p></li>`).join("");

  const problems = oracle.acute_problems || [];
  const head = `<p class="ai-sub">Acute problems it listed
    ${problems.length ? `(${problems.length})` : ""}</p>`;
  $("ai-problems").innerHTML = head + (problems.length
    ? problems.map((pr, i) => `<div class="ai-prob">
        <div class="ai-prob-head"><span class="ai-prob-name">${esc(pr.problem_name)}</span>
          ${pr.change ? `<span class="ai-prob-change">${esc(pr.change)}</span>` : ""}</div>
        <p class="ai-prob-why">${esc(pr.rationale || "")}</p>
        ${evidenceBlock("p" + i, pr)}</div>`).join("")
    : `<p class="ai-none">${oracle.acute_problems_assessable === false
        ? "It judged the problems unassessable here."
        : "It listed none for this window."}</p>`)
    + timeCriticalHtml(oracle.time_critical, oracle.recommended_actions);
  box.hidden = false;
}

// ---------------------------------------------------------------------------
// Oracle validation, --view evidence | suggestion (2026-11-02)
//
// Above the question, in the Oracle's colour. evidence: the records it cited for
// this half hour's direction, picked out of the stay and highlighted in the
// timeline - nothing it said about them. suggestion: its label and reasoning with
// the same records; the label is preselected (draftFrom), the answer stays the
// physician's. Which of the two was on screen is saved with every answer.
// ---------------------------------------------------------------------------
const SUPPORT = () => (S.data && S.data.support) || null;
const citedIds = () => { const s = SUPPORT();
  return s && !s.missing && s.cited ? [...new Set([...s.cited, ...(s.tc_cited || [])])] : []; };

// The cited records laid out the way a chart reads (2026-11-08: the sentences were hard to scan).
// What was known by the end of the half hour first, what was charted after it below;
// within each, one block per kind of record and one line per charting time, the values as short chips
// (blood pressure as "NIBP 137/80 mean 99"); notes as a short excerpt. Values and times only - no reading
// of them. A chip opens its chart, a note the timeline at that record.
const EVP_ORDER = ["vital", "lab", "airway", "drug", "culture"];
const EVP_LABEL = { vital: "Vital signs", lab: "Laboratory", airway: "Ventilation", drug: "Drugs and infusions",
  culture: "Microbiology", note: "Notes" };
const EVP_SHORT = [[/^Heart rate$/i, "HR"], [/^Heart rhythm$/i, "Rhythm"], [/^Respiratory rate.*/i, "RR"],
  [/^(Oxygen|O2) saturation.*/i, "SpO₂"], [/^Temperature.*/i, "Temp"], [/^Central venous pressure.*/i, "CVP"]];
const evpName = (r) => {
  let n = String(r.name || "").replace(/^(IN|OUT|PROC|CULTURE) /, "").replace(/ \(Blood\)$/, "");
  for (const [re, s] of EVP_SHORT) if (re.test(n)) return s;
  return n;
};
const evpUnit = (u) => !u ? "" : ({ bpm: "/min", "breaths/min": "/min", "insp/min": "/min" }[u] || u);
// "AF (Atrial Fibrillation)" -> "AF"; the full text stays in the chip's title
const evpValue = (v) => String(v).replace(/^(\S{1,6}) \(.+\)$/, "$1");
function evpChips(rows) {
  const chips = [], used = new Set();
  // blood pressure: systolic, diastolic and mean of one site charted together become one chip
  const bp = {};
  for (const r of rows) {
    const m = /^(Systolic|Diastolic|Mean)\b.*pressure\s*\(([^)]+)\)/i.exec(r.name || "");
    if (!m || r.value == null) continue;
    const site = /non-invasive/i.test(m[2]) ? "NIBP" : /arterial/i.test(m[2]) ? "ABP" : m[2];
    (bp[site] = bp[site] || {})[m[1].toLowerCase()] = r;
  }
  for (const [site, x] of Object.entries(bp)) {
    const first = x.systolic || x.mean || x.diastolic;
    // "137/80 mean 99"; with a value missing, "sys 78 mean 40" rather than "78/–"
    const parts = x.systolic && x.diastolic ? [`${x.systolic.value}/${x.diastolic.value}`]
      : [x.systolic ? `sys ${x.systolic.value}` : "", x.diastolic ? `dia ${x.diastolic.value}` : ""];
    const v = [...parts, x.mean ? `mean ${x.mean.value}` : ""].filter(Boolean).join(" ");
    chips.push({ id: first.id, name: site, value: v, title: `${site} mmHg` });
    Object.values(x).forEach((r) => used.add(r.id));
  }
  for (const r of rows) {
    if (used.has(r.id)) continue;
    const v = r.value == null || r.value === "collected" ? "" : evpValue(r.value);
    const name = evpName(r), unit = ["HR", "RR"].includes(name) ? "" : evpUnit(r.unit);
    chips.push({ id: r.id, name, value: v ? `${v}${unit ? " " + unit : ""}`.replace(" %", "%") : "",
      title: `${r.name}${r.value == null ? "" : `: ${r.value}${r.unit ? " " + r.unit : ""}`}` });
  }
  return chips.map((c) => `<button type="button" class="evp-v" data-find="${esc(c.id)}" title="${esc(c.title)}">${
    esc(c.name)}${c.value ? ` <b>${esc(c.value)}</b>` : ""}</button>`).join("");
}
function evpBlock(recs) {
  const groups = new Map();
  for (const r of recs) {
    const g = r.type === "note" ? "note" : (r.group || "other");
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(r);
  }
  const order = [...EVP_ORDER, ...groups.keys(), "note"].filter((k, i, a) => a.indexOf(k) === i && groups.has(k));
  const label = (g) => EVP_LABEL[g] || (S.data.groups[g] && S.data.groups[g].label) || "Other";
  return order.map((g) => {
    const rows = groups.get(g).sort((a, b) => (a.t ?? 0) - (b.t ?? 0));
    if (g === "note") {
      return `<div class="evp-g"><p class="evp-gh">${esc(label(g))}</p>${rows.map((r) => {
        const body = String(r.text || "").replace(/\s+/g, " ").trim();
        return `<button type="button" class="evp-note" data-find="${esc(r.id)}" title="show in the timeline">
          <span class="evp-note-h"><span class="evp-t">${r.t == null ? "—" : hhmm(r.t)}</span>
            <b>${esc(r.name)}</b>${r.description ? ` · ${esc(r.description)}` : ""}</span>
          <span class="evp-ex">${noteText(body.slice(0, 320))}${body.length > 320 ? "…" : ""}</span></button>`;
      }).join("")}</div>`;
    }
    const byTime = new Map();
    for (const r of rows) {
      const k = r.t == null ? "—" : hhmm(r.t);
      if (!byTime.has(k)) byTime.set(k, []);
      byTime.get(k).push(r);
    }
    return `<div class="evp-g"><p class="evp-gh">${esc(label(g))}</p>${[...byTime.entries()].map(([k, rs]) =>
      `<div class="evp-row"><span class="evp-t">${esc(k)}</span><span class="evp-chips">${evpChips(rs)}</span></div>`).join("")}</div>`;
  }).join("");
}
function evidenceProse(ids, after) {
  const recs = ids.map((i) => S.data.records.find((x) => x.id === i)).filter(Boolean);
  if (!recs.length) return "";
  const now = recs.filter((r) => !after.has(r.id)), later = recs.filter((r) => after.has(r.id));
  return `<div class="evp">${now.length ? (later.length ? `<p class="evp-sec">Known by the end of this half hour</p>` : "")
      + evpBlock(now) : ""}${later.length ? `<div class="evp-later"><p class="evp-sec">Charted after this half hour
      <span>hindsight</span></p>${evpBlock(later)}</div>` : ""}</div>`;
}

// What matters in this half hour, without an assessment (bin/oracle_key_findings.py; 2026-11-08), read like a
// handover. One line per finding, its records as chips that
// open them.
function findingsHtml(list) {
  // v2 (2026-11-08): one paragraph, like a handover; a sentence opens
  // the first record it rests on. What was charted after the half hour follows, marked, in its own line.
  const sentence = (f) => `<span class="kf-s" ${(f.evidence_ids || []).length ? `data-find="${esc(f.evidence_ids[0])}"
    title="${esc((f.evidence_ids || []).length)} record(s) · click to open the first"` : ""}>${esc(f.finding)}</span>`;
  const now = list.filter((f) => !f.after_window), later = list.filter((f) => f.after_window);
  const head = `<p class="kf-head">What matters here <span>no assessment · the direction is yours</span></p>`;
  // v4 (2026-11-08): always the four systems, a short line each and no assessment, under the names and in the
  // order of the suggestion's reading per system, so both conditions of the crossover show the same four lines
  // and differ only by the suggestion
  if (list.some((f) => f.system)) {
    const names = Object.fromEntries((S.data.domains || []).map((d) => [d.key, d.label]));
    const row = (f) => `<div class="kf-row${f.system === "later" ? " kf-row-later" : ""}"><span class="kf-sys">${
      f.system === "later" ? `<span class="ev-tag">after this half hour</span>` : esc(names[f.system] || f.system)}</span>
      <span class="kf-s${(f.evidence_ids || []).length ? "" : " kf-none"}" ${(f.evidence_ids || []).length
        ? `data-find="${esc(f.evidence_ids[0])}" title="${esc(f.evidence_ids.length)} record(s) · click to open the first"`
        : ""}>${esc(f.finding)}</span></div>`;
    return `<div class="kf">${head}<div class="kf-grid">${now.map(row).join("")}${later.map(row).join("")}</div></div>`;
  }
  return `<div class="kf">${head}
    <p class="kf-prose">${now.map(sentence).join(" ")}</p>${later.length ? `<p class="kf-prose kf-later">
    <span class="ev-tag">after this half hour</span> ${later.map(sentence).join(" ")}</p>` : ""}</div>`;
}

function renderSupport() {
  const box = $("ov-support"), s = SUPPORT();
  if (!s) { box.hidden = true; box.innerHTML = ""; return; }
  if (s.missing) {
    box.innerHTML = `<p class="ai-panel-head">Preview only</p><p class="ai-none">The Oracle has not
      labelled this half hour, so there is nothing to show here yet.</p>`;
    box.hidden = false;
    return;
  }
  if (s.blind) {
    // --blind (2026-12-14/15): no suggestion here, said with a short animation so that it is not missed;
    // the handover and the arguments per answer stay.
    const findings = s.findings && s.findings.length ? findingsHtml(s.findings) : "";
    box.innerHTML = `<div class="ov-blind" role="status"><span class="ov-blind-icon" aria-hidden="true">?</span>
        <div><b>No suggestion for this half hour.</b> Nothing is preselected: read the records and decide the
          direction yourself. What matters here and what speaks for each answer are below, as everywhere.</div></div>
      ${findings}`;
    box.hidden = false;
    // the animation runs each time a half hour without a suggestion opens
    const banner = box.querySelector(".ov-blind");
    banner.classList.remove("ov-blind-go"); void banner.offsetWidth; banner.classList.add("ov-blind-go");
    return;
  }
  const n = s.cited.length, after = new Set(s.after);
  // in sentences first, the records one by one underneath (2026-11-08)
  const records = n ? evidenceProse(s.cited, after)
    : `<p class="ai-none">It cited no record for this half hour.</p>`;
  const findings = s.findings && s.findings.length ? findingsHtml(s.findings) : "";
  // vitals, labs, drugs and ventilation are in the charts, not the timeline (chartsApart)
  const marked = !n ? "" : chartsApart()
    ? " Click a value to see it in its chart, a note to see it in the timeline."
    : " They are highlighted in the timeline too; click one to go there.";
  if (s.view === "evidence") {
    // --view crossover: the records-only block says plainly that there is no suggestion
    const none = S.ovView === "crossover" ? `<p class="ov-none"><b>Records only in this block: no suggestion.</b>
        Read the records and decide the direction yourself.</p>` : "";
    box.innerHTML = findings
      // with findings: the handover first, every record it picked out behind a click
      ? `<p class="ai-panel-head">This half hour, picked out of the whole stay
          <span>By a model that read the stay in hindsight. It gives no answer; the direction is yours.</span></p>
        ${none}${findings}<details class="val-systems ev-rests"><summary>All records it picked out (${n})${
          chartsApart() ? " · click a value for its chart" : ""}</summary>${records}</details>`
      : `<p class="ai-panel-head">Records picked out for this half hour (${n})
        <span>Picked out of the whole stay by a model that read it in hindsight. It gives no answer;
          the direction is yours.${marked}</span></p>${none}${records}`;
  } else {
    const domains = s.domains || {};
    box.innerHTML = `<p class="ai-panel-head">Suggested answer for this half hour
        <span>Written by a model that read the whole stay in hindsight. It is preselected below:
          keep it or choose another.${S.ovControls ? ` <b>Some suggestions in this session are
          deliberately wrong.</b>` : ""}</span></p>
      <ul class="ai-domain-list"><li class="ai-overall-first"><div class="dhead">
          <span class="dom">Suggestion</span>${statusChip(s.label)}</div>
        <p class="why">${esc(s.rationale)}</p></li>${(S.data.domains || []).filter((d) => domains[d.key]).map((d) =>
          `<li><div class="dhead"><span class="dom">${esc(d.label)}</span>
             ${statusChip(domains[d.key].label)}</div>
           <p class="why">${esc(domains[d.key].rationale)}</p></li>`).join("")}</ul>
      ${findings}
      <details class="val-systems ev-rests"><summary>The records it rests on (${n})${!marked ? "" : chartsApart()
        ? " · click a value for its chart" : " · highlighted in the timeline"}</summary>${records}</details>`;
  }
  // --time-critical: the same for question 2 - its records, and for a suggestion its
  // yes/no with the reasoning and the actions it recommended (1D)
  if (s.tc_cited) {
    const tcAfter = new Set(s.tc_after || []);
    const tcRecords = s.tc_cited.length ? evidenceProse(s.tc_cited, tcAfter)
      : `<p class="ai-none">It cited no record for this question.</p>`;
    box.insertAdjacentHTML("beforeend", s.view === "evidence"
      ? `<p class="ai-sub">For question 2, the intervention (${s.tc_cited.length})</p>${tcRecords}`
      : `<div class="ov-tc">${timeCriticalHtml(s.tc, s.tc.actions)}
          <details class="val-systems ev-rests"><summary>The records it rests on (${s.tc_cited.length})</summary>${
          tcRecords}</details></div>`);
  }
  box.hidden = false;
}

// The help says what the session shows: only an Oracle check with a view changes it.
function renderSupportHelp() {
  const line = {
    evidence: `<li>Above each question are the records a model picked out for that half hour,
      from the whole stay, and they are highlighted in the timeline${chartsApart()
        ? " (vitals, labs and drugs open in their chart)" : ""}. The model gives no answer;
      the direction is yours, and the rest of the record is there to read as well.</li>`,
    suggestion: `<li>Above each question is a model&rsquo;s suggested answer, with its reasoning
      and the records it rests on. The model read the whole stay in hindsight. The suggestion is
      preselected: keep it if you agree, choose another if you do not.${S.ovControls ? `
      <b>Some suggestions are deliberately wrong</b>, to check that none is taken over unread;
      you are not told which.` : ""}</li>`,
    crossover: `<li>The patients come in two blocks. In the first, above each question is a model&rsquo;s
      suggested answer with its reasoning and the records it rests on, preselected: keep it if you agree,
      choose another if you do not. In the second you see only what it picked out, with no answer: the
      direction is yours alone. The model read the whole stay in hindsight.</li>`,
  }[S.ovView];
  if (line) $("help-notes-main").insertAdjacentHTML("beforeend", line);
  if (S.ovBlind) $("help-notes-main").insertAdjacentHTML("beforeend", `<li>Some half hours come
      <b>without a suggestion</b>: then nothing is preselected and the direction is yours alone.</li>`);
}

function draftFrom(data) {
  const v = data.validation;
  if (v) {
    // Never prefilled - least of all from the agent's answer.
    return { patient_status: { label: null, rationale: "" },
             acute_problems_assessable: null, acute_problems: [] };
  }
  const three = ["improving", "stable", "deteriorating"];
  // Assisted mode starts from the Oracle's overall label - unless it abstained,
  // which the physician cannot: they have three options, as in RealICU.
  const fromOracle = data.oracle && data.mode === "assisted"
    && three.includes((data.oracle.patient_status || {}).label)
    ? { patient_status: { label: data.oracle.patient_status.label },
        acute_problems_assessable: data.oracle.acute_problems_assessable,
        acute_problems: data.oracle.acute_problems } : null;
  // An Oracle check with --view suggestion starts from the suggested label, likewise.
  const suggested = data.support && data.support.view === "suggestion"
    && three.includes(data.support.label)
    ? { patient_status: { label: data.support.label }, acute_problems_assessable: null,
        acute_problems: [] } : null;
  const saved = data.saved_review || fromOracle || suggested;
  // 1C (--time-critical): the saved answer, else a suggested one, never the reason
  const tcSaved = data.saved_review && data.saved_review.time_critical;
  const tcSuggested = data.support && data.support.tc && ["yes", "no"].includes(data.support.tc.label)
    ? data.support.tc.label : null;
  // The label may be prefilled; the reason never is - the model's sentence in
  // the clinician's own box reads back as something they wrote.
  const mine = data.saved_review && data.saved_review.patient_status;
  return {
    patient_status: {
      label: saved && saved.patient_status ? saved.patient_status.label : null,
      rationale: (mine && mine.rationale) || "",
    },
    acute_problems_assessable: saved ? saved.acute_problems_assessable : null,
    acute_problems: (saved && saved.acute_problems ? saved.acute_problems : []).map((p) => ({
      problem_name: p.problem_name, rationale: p.rationale || "",
    })),
    time_critical: { label: tcSaved ? tcSaved.label : tcSuggested,
                     rationale: (tcSaved && tcSaved.rationale) || "" },
  };
}

// ---------------------------------------------------------------------------
// the stay in brief: assembled from the record, never written by a model
// ---------------------------------------------------------------------------
function renderSynopsis() {
  const syn = S.data.synopsis;
  if (!syn) { $("synopsis").hidden = true; $("synopsis-button").hidden = true; return; }
  $("syn-headline").textContent = syn.headline;
  // The endpoint onsets (Sepsis-3, KDIGO ...) are constructs, not events, and are
  // no longer listed; the strip below shows the stay's turning points instead.
  const course = "";
  $("syn-body").innerHTML = syn.sections.map((sec) =>
    `<div class="syn-sec sec-${esc(sec.key)}"><h3>${esc(sec.title)}</h3>
      <p>${noteText(sec.text)}</p></div>`
  ).join("") + course
    + (syn.no_summary_reason ? `<div class="syn-sec"><p class="syn-quiet">
        ${esc(syn.no_summary_reason)}</p></div>` : "");
  const bits = [];
  if (syn.source_note) bits.push(`Quoted verbatim from this admission's ${syn.source_note}.`);
  bits.push("Written after the stay: it is hindsight, and it is the treating team's "
    + "account, not an assessment of any window.");
  if (syn.prior_summaries) {
    bits.push(`${syn.prior_summaries} earlier discharge summary`
      + `${syn.prior_summaries === 1 ? " is" : "s are"} in the record below as background; `
      + "neither is quoted here, because it describes a different admission.");
  }
  $("syn-source").textContent = bits.join(" ");
  // The synopsis is the discharge summary: hindsight. In a review session it is
  // always on screen - the whole stay is the context each half hour is read
  // against. In a developer session it follows the Hindsight labels switch,
  // so that switch hides *all* hindsight, not only the Oracle's labels.
  $("synopsis").hidden = showHindsight() ? false : true;
  $("synopsis-button").hidden = $("synopsis").hidden;
}

// ---------------------------------------------------------------------------
// the strip: where this half hour sits in the whole stay
// ---------------------------------------------------------------------------
function renderStrip() {
  const data = S.data, grid = data.ladder;
  if (!grid || !grid.length) { $("strip").hidden = true; return; }
  const t0 = grid[0].start_min, t1 = grid[grid.length - 1].end_min;
  const span = Math.max(1, t1 - t0);
  const pct = (t) => ((Math.min(Math.max(t, t0), t1) - t0) / span) * 100;
  const mine = new Map(S.navigation.filter((n) => n.alias === data.patient.alias)
    .map((n) => [n.window_id, n]));

  // Developer: with "Hindsight labels" on, each half hour takes the Oracle's colour (red deteriorating, grey
  // stable, green improving); with "Physician answers" on, a dot under it shows each physician's answer
  // (2026-11-20).
  const labs = S.developer ? (data.ladder_labels || {}) : {};
  const marks = grid.map((w) => {
    const nav = mine.get(w.window_id);
    const here = w.window_id === data.window.window_id;
    const state = here ? "here" : !nav ? "ctx" : nav.reviewed ? "done" : "todo";
    const width = Math.max(0.45, ((w.end_min - w.start_min) / span) * 100);
    const go = nav && !ovLocked(nav.index) ? ` data-goto="${nav.index}"` : "";
    const lab = labs[w.window_id] || {};
    const oracle = S.show.oracle ? lab.oracle : null;
    const phys = S.show.phys ? Object.entries(lab.phys || {}) : [];
    const said = (oracle ? ` · Oracle ${WORD[oracle] || oracle}` : "")
      + phys.map(([op, l]) => ` · ${op} ${WORD[l] || l}`).join("");
    const dots = phys.map(([op, l], k) => `<span class="pdot is-${esc(l)}" data-left="${
      pct(w.start_min) + width / 2}%" data-k="${k}" title="${esc(op)}: ${esc(WORD[l] || l)} · ${
      hhmm(w.start_min)}–${hhmm(w.end_min)}"></span>`).join("");
    return `<button type="button" class="sw ${state}${oracle ? ` olab is-${esc(oracle)}` : ""}" data-left="${pct(w.start_min)}%"
      data-w="${width}%"${go} title="${hhmm(w.start_min)}–${hhmm(w.end_min)}${
      nav ? (nav.reviewed ? " · reviewed" : " · to review") : " · context"}${esc(said)}"></button>${dots}`;
  }).join("");

  // Turning points read off the record (server: milestones.py). What lies after
  // this half hour is hindsight, so it follows the same switch; validation only
  // ever receives marks up to the edge.
  const events = (data.milestones || []).filter((m) =>
    // death can fall a few minutes past the last whole window
    m.at_min >= t0 && m.at_min <= t1 + 30 && (showHindsight() || m.at_min <= data.window.end_min));
  const later = (m) => m.at_min > data.window.end_min;
  const pins = events.map((m, i) =>
    `<span class="ms-tick k-${m.kind}${later(m) ? " later" : ""}" data-left="${pct(m.at_min)}%"
      data-ms="${i}" title="${esc(m.label)} · ${hhmm(m.at_min)} · ${esc(m.detail)}"></span>`).join("");

  const noteTicks = data.records.filter((r) => r.type === "note" && r.t != null
    && r.t >= t0 && r.t <= t1)
    .map((r) => `<span class="tick" data-left="${pct(r.t)}%"
      title="${esc(r.name)} ${hhmm(r.t)}"></span>`).join("");

  // Midnights on the calendar the notes are written in (server: calendar_days), so
  // "on 5-4" in a letter can be found on the rail. Hindsight views only.
  const days = (data.days || []).filter((d) => d.at_min >= t0 && d.at_min <= t1);
  const midnights = days.filter((d) => !d.edge).map((d) =>
    `<span class="midnight" data-left="${pct(d.at_min)}%"></span>`).join("");

  $("strip-rail").innerHTML = `${marks}${midnights}${noteTicks}${pins}${chartsApart()
    ? '<span class="viewport" hidden></span>' : ""}<span class="cursor"
    data-left="${pct(data.window.end_min)}%"></span>`;

  const hours = Math.ceil((t1 - t0) / 60);
  const step = hours <= 12 ? 2 : hours <= 30 ? 6 : 12;
  const ticks = [];
  // Start at the first whole tick inside the stay: a grid that does not begin
  // at t=0 otherwise stacks every early label on the left edge.
  for (let h = Math.ceil(t0 / 60 / step) * step; h * 60 <= t1; h += step) ticks.push(h);
  $("strip-axis").innerHTML = ticks.map((h) =>
    `<span data-left="${pct(h * 60)}%">${h}h</span>`).join("");
  $("strip-now").innerHTML = S.validation
    ? `Assessing <b>${hhmm(data.window.start_min)}–${hhmm(data.window.end_min)}</b>
       · ${(data.window.end_min / 60).toFixed(1)} h into the ICU stay · the record stops here`
    : `Reviewing <b>${hhmm(data.window.start_min)}–${hhmm(data.window.end_min)}</b>
    of a ${(span / 60).toFixed(1)} h stay`;
  const done = [...mine.values()].filter((n) => n.reviewed).length;
  $("strip-legend").textContent = S.validation ? ""
    : `${done} of ${mine.size} windows reviewed`;
  $("strip").hidden = false;
  renderDays(days, pct);                   // both measure, so after it is shown
  renderEvents(events, pct, later);
  syncStripHeight();                       // before anything scrolls to a half hour
}

// The strip stays on screen under the bar (style.css), so a half hour scrolled to
// has to land below both. Measured each time: its lanes of names come and go with
// the half hour under review.
function syncStripHeight() {
  const strip = $("strip");
  document.documentElement.style.setProperty("--strip-h", `${!strip.hidden
    && getComputedStyle(strip).position === "sticky" ? strip.offsetHeight + 8 : 0}px`);
}

// The date at each midnight, just right of its line. Where days are too narrow
// for every name, every other one (or fewer) is named; the lines all stay.
function renderDays(days, pct) {
  const box = $("strip-days");
  box.hidden = !days.length;
  if (!days.length) { box.innerHTML = ""; return; }
  const width = box.clientWidth, x = (d) => (pct(d.at_min) / 100) * width;
  const named = [];
  for (const d of days.filter((d) => !d.edge)) {
    if (x(d) <= width - 38 && (!named.length || x(d) - x(named[named.length - 1]) >= 50)) named.push(d);
  }
  // the day the stay starts in, at the left edge, when its midnight leaves room
  const edge = days.find((d) => d.edge);
  if (edge && (!named.length || x(named[0]) - x(edge) >= 50)) named.unshift(edge);
  box.innerHTML = named.map((d) => `<span class="day${d.edge ? " first" : ""}"
    data-left="${pct(d.at_min)}%" title="${esc(d.title)}">${esc(d.label)}</span>`).join("");
}

// The marks' names under the axis, in up to three lanes. A name that fits in no
// lane is left off; its tick on the rail still says what it is on hover.
function renderEvents(events, pct, later) {
  const box = $("strip-events");
  box.innerHTML = events.map((m, i) =>
    `<button type="button" class="ms k-${m.kind}${later(m) ? " later" : ""}" data-ms="${i}"
      title="${esc(m.label)} · ${hhmm(m.at_min)} · ${esc(m.detail)}${
      m.record ? " · click to find it in the timeline" : ""}"><i></i>${esc(m.label)}</button>`
  ).join("");
  S.milestones = events;
  const width = box.clientWidth, lanes = [];
  box.querySelectorAll(".ms").forEach((chip, i) => {
    const x = (pct(events[i].at_min) / 100) * width, w = chip.offsetWidth;
    // a flag: the dot sits on the mark, the name runs right - or left near the end
    const flip = x + w > width;
    const from = flip ? x - w : x, to = flip ? x : x + w;
    let lane = lanes.findIndex((end) => end + 6 <= from);
    if (lane < 0 && lanes.length < 3) { lanes.push(-Infinity); lane = lanes.length - 1; }
    if (lane < 0) { chip.hidden = true; return; }
    lanes[lane] = to;
    chip.classList.toggle("flip", flip);
    chip.style.left = `${from}px`;
    chip.style.top = `${lane * 19}px`;
  });
  box.hidden = !events.length;
  box.style.height = `${lanes.length * 19}px`;
}

// ---------------------------------------------------------------------------
// orientation brief
// ---------------------------------------------------------------------------
function renderBrief() {
  const brief = S.data.summary;
  if (!brief) { $("brief").hidden = true; $("brief-button").hidden = true; return; }
  $("brief-line").textContent = brief.one_line;
  $("brief-course").textContent = brief.course;
  $("brief-points").innerHTML = brief.turning_points.map((t) =>
    `<li><b>${hhmm(t.at_min)}</b>${esc(t.what)}
      <span class="mt">${esc(t.why_it_matters)}</span></li>`).join("");
  $("brief-look").innerHTML = brief.where_to_look.map((x) => `<li>${esc(x)}</li>`).join("");
  $("brief-caveats").innerHTML = brief.caveats.map((x) => `<li>${esc(x)}</li>`).join("");
  // Shown unprompted only at the start of a patient, then on demand.
  // `#brief=0` / `#brief=1` force it either way, for checking the render.
  const seen = `icu_gold_brief_${S.data.patient.alias}`;
  const forced = new URLSearchParams(location.hash.replace(/^#/, "")).get("brief");
  let already = false;
  try { already = sessionStorage.getItem(seen) === "1"; } catch (e) { /* private mode */ }
  $("brief").hidden = forced === "0" ? true : forced === "1" ? false : already;
  try { sessionStorage.setItem(seen, "1"); } catch (e) { /* ignore */ }
}

// ---------------------------------------------------------------------------
// header
// ---------------------------------------------------------------------------
function renderHeader() {
  const data = S.data;
  renderPatientPicker();
  $("orders-button").hidden = !data.orders;     // validation only: the agent's order list
  // Validation counts the whole queue: the study is one sitting, not one patient.
  const mine = S.validation ? S.navigation
    : S.navigation.filter((n) => n.alias === data.patient.alias);
  const done = mine.filter((n) => n.reviewed).length;
  $("counter").innerHTML = S.validation
    ? `<b>${done}</b> of ${mine.length} half hours assessed
       <span class="bar"><i data-w="${mine.length ? (done / mine.length * 100).toFixed(0) : 0}%"></i></span>`
    :
    `<b>${done}</b> of ${mine.length} half-hour windows reviewed
     <span class="bar"><i data-w="${mine.length ? (done / mine.length * 100).toFixed(0) : 0}%"></i></span>`;
  renderSitting();
  const p = data.patient;
  $("window-title").textContent = `${hhmm(data.window.start_min)}–${hhmm(data.window.end_min)}`;
  $("patient-context").textContent =
    [p.alias, p.age != null ? `${p.age}y` : null, p.sex, p.unit, p.diagnosis]
      .filter(Boolean).join(" · ");
  const v = VAL();
  // "Block 1 of 2 · patient 2 of 6 · half hour 1 of 2": where in the block, and
  // which of this patient's half hours.
  const ov = !v && S.data.sitting_info ? S.data.sitting_info.part : null;
  const where = ov ? `${ov.practice ? "Practice patient · not scored" : `${ov.block ? `Block ${ov.block} of ${
      ov.blocks} (${ov.condition === "suggestion" ? "with the suggestion" : "records only"})` : "Oracle validation"} · patient ${
      ov.patient} of ${ov.patients}`} · half hour ${ov.patient_half_hour} of ${ov.patient_half_hours} · `
    : v && v.part ? `${v.practice ? "Practice" : v.part.label}${v.practice ? ""
    : ` · patient ${v.part.patient} of ${v.part.patients}`} · half hour ${
    v.part.patient_half_hour} of ${v.part.patient_half_hours} · ` : "";
  const mode = v
    ? (v.arm === "PA" ? "your assessment · the agent's is shown" : "your assessment")
    : data.mode === "independent"
      ? "your independent assessment" : "correcting the model's answer";
  $("form-mode").textContent = where ? where + mode : mode.charAt(0).toUpperCase() + mode.slice(1);
  $("ladder-note").textContent = v
    ? `${data.ladder.length} windows of 30 minutes so far · the half hour under assessment is last`
    : `${data.ladder.length} windows of 30 minutes · ${mine.length} need your assessment · `
    + "the rest are context";
}

// ---------------------------------------------------------------------------
// the patient picker: every run on disk, and what labelled each patient
//
// Six runs, three prompt generations, two teachers, and the first three stays
// annotated four times over. The picker says which is which, so a label is
// never read without knowing where it came from.
// ---------------------------------------------------------------------------
const sentence = (t) => { const x = String(t || "").toLowerCase();
                          return x.charAt(0).toUpperCase() + x.slice(1); };
const shortPrompt = (v) => !v ? "not annotated"
  : v.startsWith("pre-v4") ? "prompt pre-v4" : "prompt " + v.replace(/^.*-(v\d+)$/, "$1");

function renderPatientPicker() {
  const select = $("patient-select");
  const here = S.data.patient.alias;
  if (S.validation) {
    // One queue, in order. The case label is all the page knows of the patient.
    select.innerHTML = `<option>${esc(here)}</option>`;
    select.disabled = true;
    return;
  }
  // Latest only: patients the current prompt and teacher labelled in full. The
  // open patient stays listed either way, marked, so the picker never lies
  // about what is on screen.
  const keep = (r, p) => !S.latestOnly || p.current
    || (r.run === S.currentRun && p.alias === here);
  const runs = (S.catalogue || []).slice().sort((a, b) =>
    (b.annotated || "").localeCompare(a.annotated || "") || a.run.localeCompare(b.run))
    .map((r) => ({ ...r, patients: r.patients.filter((p) => keep(r, p)) }))
    .filter((r) => r.patients.length);
  if (!runs.length) {                       // no catalogue: the old, run-local list
    const aliases = [...new Set(S.navigation.map((n) => n.alias))];
    select.innerHTML = aliases.map((a) =>
      `<option value="${esc(S.currentRun)}::${esc(a)}"${a === here ? " selected" : ""}>${esc(a)}</option>`).join("");
    return;
  }
  select.innerHTML = runs.map((r) => {
    const open = r.run === S.currentRun;
    const label = `${open ? "● " : ""}${r.run} — ${r.prompt_versions.map(shortPrompt).join(", ") || "not annotated"}`
      + ` · ${r.teachers.join(", ") || "no teacher"} · ${r.windows_scheme}${r.annotated ? " · " + r.annotated : ""}`;
    return `<optgroup label="${esc(label)}">${r.patients.map((p) => {
      const dx = sentence(p.diagnosis).slice(0, 44);
      const also = p.also_in.length ? ` · also in ${p.also_in.length} other run${p.also_in.length > 1 ? "s" : ""}` : "";
      const title = `${p.alias}, ICU stay ${p.icustay_id}: ${sentence(p.diagnosis)}. `
        + `${p.labelled_windows} of ${p.windows} windows labelled by ${p.teacher || "no teacher"} `
        + `(${shortPrompt(p.prompt_version)}).`
        + (p.also_in.length ? ` Same ICU stay in: ${p.also_in.join(", ")}.` : "");
      const older = S.latestOnly && !p.current ? " · older version" : "";
      return `<option value="${esc(r.run)}::${esc(p.alias)}" title="${esc(title)}"
        ${open && p.alias === here ? "selected" : ""}>${esc(p.alias)} · ${esc(dx)} · ${p.windows} win${esc(also)}${older}</option>`;
    }).join("")}</optgroup>`;
  }).join("");
}

const LATEST_STORE = "icu_gold_latest_only";

function renderLatestSwitch() {
  const el = $("sw-latest");
  el.setAttribute("aria-checked", String(S.latestOnly));
  el.classList.toggle("on", S.latestOnly);
  const o = (S.currentSpec || {}).oracle || {};
  const agent = (S.currentSpec || {}).agent_prompt;
  el.title = `Only patients labelled in full by ${o.model || "?"} · ${o.effort || "?"} · `
    + `${o.prompt_version || "?"}, and only agent runs from ${agent || "the current status prompt"}`;
}

function setLatest(on) {
  S.latestOnly = on;
  try { localStorage.setItem(LATEST_STORE, on ? "1" : "0"); } catch (e) { /* fine */ }
  renderLatestSwitch();
  renderPatientPicker();
  renderAgentPanel();
  renderRefDivider();
  renderLadder();
}

// An agent run from an earlier status prompt is hidden under Latest only.
const agentShown = (agent) => !!agent && (!S.latestOnly || !!agent.current_prompt);

async function switchTo(run, alias) {
  if (S.dirty && !window.confirm("This window has unsaved answers. Leave it?")) {
    renderPatientPicker(); return;
  }
  const response = await fetch("/switch", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Review-Token": S.token },
    body: JSON.stringify({ run, alias }),
  });
  const result = await response.json();
  if (!response.ok) { renderPatientPicker(); return fail(result.error); }
  S.dirty = false;
  // Keep the switches and any other hash settings; replace only the index.
  const hash = new URLSearchParams(location.hash.replace(/^#/, ""));
  hash.set("i", String(result.index));
  hash.set("open", "0");           // arrive on the new patient's timeline
  location.hash = hash.toString();
  location.reload();
}

// ---------------------------------------------------------------------------
// the ladder: every half hour, in order, with one icon per kind of finding
// ---------------------------------------------------------------------------
function renderLadder() {
  const data = S.data, here = data.window.window_id;
  // this patient's only: window ids repeat across patients (w00390 is a half hour of several stays), and a
  // reviewed one of another patient showed here as "reviewed" (fixed 2026-11-08)
  const reviewed = new Set(S.navigation.filter((n) => n.reviewed && n.alias === data.patient.alias)
    .map((n) => n.window_id));
  const queued = new Map(S.navigation.filter((n) => n.alias === data.patient.alias)
    .map((n) => [n.window_id, n.index]));
  const turns = (data.summary ? data.summary.turning_points : []).slice()
    .sort((a, b) => a.at_min - b.at_min);

  // Records that fall outside every window still belong somewhere: pre-ICU
  // history and anything charted after the last window are attached to the
  // nearest end rather than dropped.
  const buckets = new Map(data.ladder.map((w) => [w.window_id, []]));
  const before = [], after = [];
  const first = data.ladder[0], last = data.ladder[data.ladder.length - 1];
  for (const record of data.records) {
    if (inChart(record)) continue;           // Oracle check: shown in a chart window instead
    if (record.t == null) { before.push(record); continue; }
    if (record.t < first.start_min) { before.push(record); continue; }
    const window = data.ladder.find((w) => record.t >= w.start_min && record.t < w.end_min);
    if (window) buckets.get(window.window_id).push(record);
    else if (record.t >= last.end_min) after.push(record);
  }

  const html = [];
  if (before.length) html.push(rung({ window_id: "__before", start_min: null, end_min: null },
    before, { state: "context", label: "Before this ICU stay",
              open: !S.collapsed.has("__before") }));

  let quiet = [];
  const flushQuiet = () => {
    if (!quiet.length) return;
    const a = quiet[0], b = quiet[quiet.length - 1];
    html.push(`<div class="rung context" data-from="${a.start_min}" data-to="${b.end_min}"><div class="node">${icon("other")}</div>
      <div class="quiet">${hhmm(a.start_min)}–${hhmm(b.end_min)} · nothing ${chartsApart() ? "else " : ""}charted
      ${quiet.length > 1 ? `· ${quiet.length} windows` : ""}</div></div>`);
    quiet = [];
  };

  let edgeDone = false;
  for (const window of data.ladder) {
    const records = buckets.get(window.window_id);
    const isHere = window.window_id === here;
    const state = isHere ? "here"
      : reviewed.has(window.window_id) ? "done"
        : queued.has(window.window_id) ? "todo" : "context";
    if (state === "context" && !records.length) { quiet.push(window); continue; }
    flushQuiet();
    while (turns.length && turns[0].at_min < window.end_min) {
      const turn = turns.shift();
      html.push(`<div class="turn">${icon("procedure")} ${hhmm(turn.at_min)} ·
        ${esc(turn.what)}</div>`);
    }
    html.push(rung(window, records, {
      state, open: isHere || !S.collapsed.has(window.window_id),
      index: queued.get(window.window_id),
    }));
    if (isHere && !edgeDone) {
      html.push(S.validation
        ? `<div class="edge">decision time ${hhmm(window.end_min)} · the record stops
            here &mdash; nothing after it is shown</div>`
        : `<div class="edge">decision time ${hhmm(window.end_min)} ·
        everything below is hindsight</div>`);
      edgeDone = true;
    }
  }
  flushQuiet();
  while (turns.length) {
    const turn = turns.shift();
    html.push(`<div class="turn">${icon("procedure")} ${hhmm(turn.at_min)} ·
      ${esc(turn.what)}</div>`);
  }
  if (after.length) html.push(rung({ window_id: "__after", start_min: null, end_min: null },
    after, { state: "context", label: "After the last window",
             open: !S.collapsed.has("__after") }));

  $("ladder").innerHTML = html.join("");
  // --view evidence | suggestion: the records the Oracle cited, marked where they sit
  for (const id of citedIds()) {
    for (const el of $("ladder").querySelectorAll(`[data-record="${CSS.escape(id)}"]`)) {
      (el.closest(".item.g-note") || el).classList.add("cited");
    }
  }
  // Oracle check: only the kinds the timeline still holds; the rest are in the charts
  $("legend").innerHTML = Object.entries(data.groups)
    .filter(([key]) => !chartsApart() || !CHART_GROUPS.has(key))
    .map(([, g]) => `<span>${icon(g.icon)}${esc(g.label)}</span>`).join("");
  // Scroll the ladder's own container, never the page - and only when the
  // window under review has actually changed. renderLadder runs again on every
  // form edit and on every expand, so centring unconditionally made reading
  // ahead impossible: opening a later note threw the reader back to the half
  // hour being scored. Position is otherwise preserved across re-renders.
  // The page is the only scroll. It follows the window under review only when
  // that changes while the assessment is open - reading ahead, expanding a
  // note or answering a question never moves it, and a closed assessment
  // leaves the reader wherever they are (the synopsis first, on arrival).
  anchorPanel();
  if (S.panelOpen && S.scrolledFor !== here) {
    const node = $("ladder").querySelector(".rung.here");
    if (node) {
      node.scrollIntoView({ block: "start" });
      // its place is under the bar and the strip, whose height can still change
      const find = () => $("ladder").querySelector(".rung.here");
      holdInView(find, () => parseFloat(getComputedStyle(find() || node).scrollMarginTop) || 0);
    }
    S.scrolledFor = here;
  }
  applyInView();
}

// Keep one element where it is on screen while the layout around it settles.
// Opening a review narrows the ladder to make room for the panel: every row
// above re-wraps and grows, and a half hour scrolled to just before that ended
// up half a screen further down - measured 2026-10-19 (then with the animated
// split, removed 2026-11-02), the row put at 89 px settled at 555-861 px.
// The element is followed frame by frame until the layout has stopped moving;
// any wheel, key, touch or press by the reader hands the page back at once.
// ``top`` is where it should stay (a number, or a function read each frame).
let holding = null;
function holdInView(find, top = find()?.getBoundingClientRect().top) {
  if (holding) holding();
  if (top == null) return;
  const want = typeof top === "function" ? top : () => top;
  const ws = $("workspace");
  const types = ["wheel", "touchstart", "keydown", "pointerdown"];
  let stopped = false, frames = 0, still = 0;
  const stop = () => {
    stopped = true;
    for (const type of types) window.removeEventListener(type, stop, { capture: true });
    if (holding === stop) holding = null;
  };
  for (const type of types) window.addEventListener(type, stop, { capture: true, passive: true });
  holding = stop;
  const step = () => {
    if (stopped) return;
    const node = find();
    if (!node) return stop();
    const off = node.getBoundingClientRect().top - want(), y = window.scrollY;
    if (Math.abs(off) >= 1) window.scrollBy(0, off);
    // at the end of the page it cannot get there; that counts as settled too
    still = Math.abs(off) < 1 || window.scrollY === y ? still + 1 : 0;
    anchorPanel();
    const moving = !!ws && typeof ws.getAnimations === "function" && ws.getAnimations().length > 0;
    if (++frames > 150 || (!moving && still >= 6)) return stop();
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// The assessment sits beside the half hour it is about: its top is lined up
// with that row of the timeline and it scrolls with it, so there is one page
// and one scroll, and the answer is visibly attached to its window.
function anchorPanel() {
  const box = document.querySelector(".assess-sticky");
  if (!box) return;
  const node = S.panelOpen ? $("ladder").querySelector(".rung.here") : null;
  const stacked = window.matchMedia("(max-width: 760px)").matches;
  if (!node || stacked) { box.style.marginTop = "0px"; return; }
  const column = $("assessment-pane").getBoundingClientRect().top;
  box.style.marginTop = `${Math.max(0, Math.round(node.getBoundingClientRect().top - column))}px`;
}
window.addEventListener("resize", () => anchorPanel());


const NODE_ICON = { here: "here", done: "tick", todo: "other", context: "other" };

function rung(window, records, opts) {
  const groups = new Map();
  for (const record of records) {
    if (!groups.has(record.group)) groups.set(record.group, []);
    groups.get(record.group).push(record);
  }
  const order = Object.keys(S.data.groups);
  const sorted = [...groups.entries()].sort((a, b) => order.indexOf(a[0]) - order.indexOf(b[0]));
  const tag = opts.state === "here" ? '<span class="wtag here">reviewing now</span>'
    : opts.state === "done" ? '<span class="wtag done">✓ reviewed</span>'
      : opts.state === "todo" ? '<span class="wtag todo">to review</span>' : "";
  const marks = ladderMarks(window.window_id);
  // One way in: every half hour that can be assessed has a button, including
  // the current one while the assessment is closed. A reviewed one reopens.
  const go = opts.index == null ? ""
    : opts.state === "here" && S.panelOpen ? ""
    : S.validation && opts.state !== "here" ? ""
    : ovLocked(opts.index) ? '<span class="wtag later">answered in time order</span>'
    : opts.state === "done"
      ? `<button class="wgo quiet" data-goto="${opts.index}">${OV() ? "Change your answer" : "Open review"}</button>`
      : `<button class="wgo" data-goto="${opts.index}">Review this window</button>`;
  const title = opts.label
    ? esc(opts.label)
    : `${hhmm(window.start_min)}–${hhmm(window.end_min)}`;
  const body = opts.open
    ? sorted.map(([group, rows]) => groupBlock(group, rows)).join("")
    : (records.length
      // what was charted in this half hour, by kind - a way in, not a tally (2026-10-05)
      ? `<button class="batch" data-open="${esc(window.window_id)}">Show what was charted:
          ${sorted.map(([g]) => S.data.groups[g].label.toLowerCase()).join(" · ")}</button>`
      : "");
  // The half hour under review opens every overview at its decision time, without
  // hunting for a vitals or drug line first - one button per tab of the window that
  // opens, named as the tab is (2026-11-02). In the Oracle check each button
  // opens a window holding that one view.
  const views = opts.state !== "here" ? "" : `<div class="wviews"><span>${chartsApart() ? "Charts" : "View all"}</span>${[
      ["vitals", "", "Vitals"], ["labs", "", "Labs"], ["record", "", "Record"],
      ...(S.data.orders ? [["orders", "", "Orders"]] : [])]
    .map(([tab, sec, text]) => `<button type="button" class="ov-jump" data-ov-open="${tab}"
      data-ov-section="${sec}" data-ov-at="${window.end_min}">${text}</button>`).join("")}</div>`;
  return `<div class="rung ${opts.state}" data-window="${esc(window.window_id)}"${window.start_min != null
    ? ` data-from="${window.start_min}" data-to="${window.end_min}"` : ""}>
    <div class="node">${icon(NODE_ICON[opts.state])}</div>
    <div class="whead"><span class="wtime">${title}</span>${tag}<span class="wcount"></span>${go}</div>
    ${views}
    ${marks ? `<div class="wmarks">${marks}</div>` : ""}
    <div class="items">${body}</div></div>`;
}

// One line per charting time and panel. Inside a line every finding has a fixed
// place (grouping.LAYOUT on the server), so HR leads the vitals and PEEP sits
// in the ventilator settings in every half hour, and two charting times are
// never merged under the first one's clock.
function groupBlock(group, rows) {
  if (group === "note") {
    // MIMIC-III keeps every save of a note as its own row: same category,
    // description and charted time, filed later, text longer. One card per
    // note - its latest save on this page - with the earlier saves on request.
    const notes = new Map();
    for (const r of rows) {
      const key = `${String(r.name || "").trim()}|${String(r.description || "").trim()}|${r.t}`;
      if (!notes.has(key)) notes.set(key, []);
      notes.get(key).push(r);
    }
    return [...notes.values()].map((saves) => {
      saves.sort((a, b) => (a.a ?? a.t) - (b.a ?? b.t));
      return noteCard(saves[saves.length - 1], saves.slice(0, -1));
    }).join("");
  }
  const table = (S.data.groups[group] || {}).panels || [{ key: "", label: "", muted: false }];
  const lines = new Map();
  const minuteOf = snapMinutes(rows);
  for (const r of rows) {
    const L = r.layout || { p: table[table.length - 1].key, pr: table.length - 1, r: 999 };
    const minute = minuteOf(r);
    const key = `${minute}|${String(L.pr).padStart(3, "0")}`;
    if (!lines.has(key)) lines.set(key, { minute, t: r.t, pr: L.pr, rows: [] });
    const line = lines.get(key);
    if (r.t != null && Math.floor(r.t) === minute) line.t = r.t;   // the reading's own clock
    line.rows.push(r);
  }
  let last = null;
  return [...lines.values()]
    .sort((a, b) => a.minute - b.minute || a.pr - b.pr)
    .map((line) => {
      // The icon and the clock once per charting time; the panels under it indent.
      const first = line.minute !== last;
      last = line.minute;
      return itemLine(group, line, table[line.pr] || table[table.length - 1], first);
    }).join("");
}

// A part of one reading filed a few minutes after the rest (a cuff mean charted
// after its systolic/diastolic, a temperature site after the temperature) joins
// that reading instead of opening a line of its own. Five minutes at most, and
// only into a reading that lacks that part.
const SNAP_MINUTES = 5;
function snapMinutes(rows) {
  const own = (r) => (r.t == null ? -1e9 : Math.floor(r.t));
  const slotsAt = new Map();
  const partOf = (r) => {
    const c = r.layout && r.layout.c;
    return c && c.includes(".") ? c.split(".") : null;
  };
  for (const r of rows) {
    const part = partOf(r);
    if (!part) continue;
    const key = `${part[0]}|${own(r)}`;
    if (!slotsAt.has(key)) slotsAt.set(key, new Set());
    slotsAt.get(key).add(part[1]);
  }
  const moved = new Map();
  for (const r of rows) {
    const part = partOf(r);
    if (!part || r.t == null) continue;
    const [kind, slot] = part, m = own(r), here = slotsAt.get(`${kind}|${m}`);
    if (here.size > 1) continue;
    let best = null;
    for (const [key, slots] of slotsAt) {
      const [k2, m2] = key.split("|");
      const d = Math.abs(Number(m2) - m);
      if (k2 !== kind || d === 0 || d > SNAP_MINUTES || slots.has(slot) || !slots.size) continue;
      if (!best || d < best.d) best = { m: Number(m2), d, slots };
    }
    if (best) { moved.set(r.id, best.m); best.slots.add(slot); here.delete(slot); }
  }
  return (r) => (moved.has(r.id) ? moved.get(r.id) : own(r));
}

// Numbers the chart stores to four decimals (rate x time, unit conversions)
// print as a clinician would write them; anything already short is untouched.
function fmtVal(v) {
  const text = String(v);
  if (!/^-?\d+\.\d{4,}$/.test(text)) return text;
  const n = Number(text);
  return String(Math.abs(n) >= 10 ? +n.toFixed(1) : +n.toFixed(2));
}

// What a span running at the edge shows (label_review_gui._running_at, the agent's
// CurrentTherapy and Procedures, 2026-10-30): since when and for how long, how its rate got
// there, a fluid's volume so far - never its end, total or how it ended.
function runningBits(r) {
  const x = r.extra || {}, t = x.trend || {}, bits = [];
  const proc = String(r.source || "").startsWith("PROCEDUREEVENTS");
  bits.push(`${proc ? "in place" : "running"} since ${hhmm(r.t)}${x.running_for ? `, for ${x.running_for}` : ""}`);
  if (x.as_started) bits.push(`${x.as_started} as started`);
  if (t.previous) bits.push(`${t.direction} from ${t.previous} at ${hhmm(t.changed)}`);
  if (t.max_6h) bits.push(`max ${t.max_6h} in the last 6 h`);
  if (x.so_far) bits.push(`${x.so_far} so far`);
  return bits;
}

function shortName(group, r) {
  if (r.layout && r.layout.s) return r.layout.s;
  let name = String(r.name || "").replace(/^(IN|OUT|PROC|CULTURE) /, "");
  if (group === "lab") name = name.replace(/ \((Blood|BLOOD|Urine|URINE)\)$/, "");
  return name;
}

function valSpan(r) {
  if (!r) return '<span class="val gap">–</span>';
  return `<span class="val" data-record="${esc(r.id)}" title="${esc(r.name)}">${esc(fmtVal(r.value))}</span>`;
}

const UNIT_TEXT = { degC: "°C", degF: "°F", "mm Hg": "mmHg", units: "" };
const unitOf = (r) => {
  const unit = r && r.unit ? (UNIT_TEXT[r.unit] ?? r.unit) : "";
  return unit ? `<span class="u">${esc(unit)}</span>` : "";
};

// Parts that are one reading, printed as one.
const COMBO = {
  bp: (p) => [p.s || p.d ? `${valSpan(p.s)}/${valSpan(p.d)}` : "",
               p.m ? `<span class="mt">mean</span> ${valSpan(p.m)}` : ""]
    .filter(Boolean).join(" ") + unitOf(p.s || p.d || p.m),
  gcs: (p) => ["e", "v", "m"].filter((k) => p[k]).map((k) =>
    `${/^\d+$/.test(String(p[k].value)) ? k.toUpperCase() : `${k.toUpperCase()} `}${valSpan(p[k])}`).join(" "),
  temp: (p) => `${valSpan(p.v)}${unitOf(p.v)}${p.site ? ` <span class="mt">${valSpan(p.site)}</span>` : ""}`,
  ie: (p) => `${valSpan(p.i)}:${valSpan(p.e)}`,
  lung: (p) => {
    const lobes = ["rul", "rll", "lul", "lll"].filter((k) => p[k]);
    const same = lobes.length === 4 && lobes.every((k) => String(p[k].value) === String(p.rul.value));
    if (same) {
      return `${valSpan(p.rul)} <span class="mt">(all lobes${lobes.slice(1).map((k) =>
        `<span data-record="${esc(p[k].id)}"></span>`).join("")})</span>`;
    }
    return lobes.map((k) => `<span class="mt">${k.toUpperCase()}</span> ${valSpan(p[k])}`).join(", ");
  },
  pupil: (p) => [["R", "sr", "rr"], ["L", "sl", "rl"]].filter(([, a, b]) => p[a] || p[b])
    .map(([side, a, b]) => `<span class="mt">${side}</span> ${p[a] ? valSpan(p[a]) : ""}${p[a] && p[b] ? " " : ""}${p[b] ? valSpan(p[b]) : ""}`)
    .join(", "),
};
const COMBO_KIND = { abp: "bp", nbp: "bp", pap: "bp", gcs: "gcs", temp: "temp", ie: "ie",
                     lung: "lung", pupil: "pupil" };

function itemLine(group, line, panel, first) {
  const meta = S.data.groups[group];
  const rows = [...line.rows].sort((a, b) =>
    ((a.layout || {}).r ?? 999) - ((b.layout || {}).r ?? 999)
    || String(a.name).localeCompare(String(b.name)));
  const parts = [], combos = new Map(), aside = [];
  for (const r of rows) {
    const c = r.layout && r.layout.c;
    if (c === "aside") { aside.push(r); continue; }
    if (c === "lead") { parts.push({ lead: r }); continue; }
    if (c) {
      const [key, slot] = c.split(".");
      const combo = combos.get(key);
      if (!combo) {
        const fresh = { combo: key, label: shortName(group, r), slots: { [slot]: r } };
        combos.set(key, fresh); parts.push(fresh); continue;
      }
      if (!combo.slots[slot]) { combo.slots[slot] = r; continue; }
      // a second reading of the same slot at the same minute: print it as itself
    }
    parts.push(r);
  }
  const shown = parts.slice(0, 40);
  const html = shown.map((part) => {
    if (part.lead) return `<span class="pair lead">${valSpan(part.lead)}</span>`;
    if (part.combo) {
      return `<span class="pair"><span class="nm">${esc(part.label)}</span> ${
        COMBO[COMBO_KIND[part.combo]](part.slots)}</span>`;
    }
    const r = part, x = r.extra || {}, bits = [];
    if (x.rate != null) bits.push(`${esc(fmtVal(x.rate))} ${esc(x.rate_unit || "")}`.trim());
    // A span still running at the edge carries the edge as its end (agent_records).
    if (x.end != null) bits.push(...(x.running ? runningBits(r).map(esc) : [`until ${hhmm(x.end)}`]));
    if (x.organism) bits.push(esc(x.organism));
    if (x.result) bits.push(esc(x.result));
    if (x.interpretation) bits.push(esc(x.interpretation));
    if (x.status && x.status !== "FinishedRunning") bits.push(esc(String(x.status).toLowerCase()));
    // The lab's own range; a single-point range (0-0, "negative") says nothing a
    // clinician does not already read off the value, as in the agent's Labs text.
    if (x.ref && x.ref[0] !== x.ref[1]) bits.push(`ref ${esc(x.ref[0])}–${esc(x.ref[1])}`);
    if (x.flag) bits.push(esc(x.flag));
    const value = (r.value == null || r.value === "collected") ? ""
      : ` <span class="val">${esc(fmtVal(r.value))}${unitOf(r)}</span>`;
    return `<span class="pair" data-record="${esc(r.id)}"><span class="nm" title="${esc(r.name)}">${
      esc(shortName(group, r))}</span>${value}${bits.length ? ` <span class="mt">(${bits.join(" · ")})</span>` : ""}</span>`;
  }).join('<span class="sep"> · </span>');
  const more = parts.length > shown.length ? ` <span class="mt">+${parts.length - shown.length} more</span>` : "";
  // What the sample was drawn on belongs to the report, after its results.
  const tail = aside.length ? `<span class="aside">${parts.length ? " — " : ""}sample: ${aside.map((r) =>
    `${r.layout.s ? `${esc(r.layout.s)} ` : ""}${valSpan(r)}${unitOf(r)}`).join(", ")}</span>` : "";
  // Beside the clock of a vitals or lab line: the whole picture, one click away,
  // opened at this time.
  const JUMPS = {
    vital: ["vitals", "", "View all vitals", "every vital sign as a chart"],
    lab: ["labs", "", "View all labs", "every lab result as a table"],
    drug: ["record", "meds", "View all medication", "every drug on one time axis, as on an anaesthesia record"],
    airway: ["record", "vent", "View all ventilation", "every ventilator setting on one time axis, coloured by mode"],
    output: ["record", "output", "View all output", "urine, drains and tubes on one time axis, with totals"],
  };
  const jumpTo = group === "neuro" && panel.key === "icp"
    ? ["record", "vitals", "View ICP trend", "intracranial and cerebral perfusion pressure with the vital signs"]
    : JUMPS[group];
  const jump = first && jumpTo && line.t != null
    ? `<button type="button" class="ov-jump" data-ov-open="${jumpTo[0]}" data-ov-section="${jumpTo[1]}"
        data-ov-at="${line.t}" title="Open ${jumpTo[3]}, at ${hhmm(line.t)}">${jumpTo[2]}</button>`
    : "";
  return `<div class="item g-${group}${TIER[group] ? " " + TIER[group] : ""}${panel.muted ? " muted" : ""}${
    first ? "" : " cont"}">${icon(meta.icon)}
    <div class="body">${panel.label ? `<span class="pl">${esc(panel.label)}</span>` : ""}${html}${more}${tail}</div>
    ${jump}<span class="at">${first ? hhmm(line.t) : ""}</span></div>`;
}

// Two tiers of weight in the timeline (2026-09-24: reports and the
// examination matter but were easy to overlook). What an
// overview tab already shows - vitals, labs, drugs, ventilation - is quieter,
// one click from its chart or table; what no tab shows keeps full weight.
const TIER = { vital: "sum", lab: "sum", drug: "sum", airway: "sum",
               exam: "key", neuro: "key", culture: "key", procedure: "key", output: "key" };

// Oracle check (2026-11-07): what a chart window
// shows is left out of the timeline, so nothing is read twice - vital signs and ICP
// (Vitals, Record), labs (Labs), every drug and the ventilator (Record). Each button
// on the half hour under review opens one window with that one view, no tabs. The
// timeline keeps the notes, the examination, neurology, outputs, cultures,
// procedures and the rest. The reader study keeps the tabbed overview as it was.
const CHART_GROUPS = new Set(["vital", "lab", "drug", "airway"]);
const chartsApart = () => !!S.oracleCheck;
const inChart = (r) => chartsApart() && (CHART_GROUPS.has(r.group) || isIcp(r));
const chartFor = (r) => (r.group === "lab" ? "labs" : "record");

// A report is labelled by what it is, with its key sentence on top: the
// radiologist's impression, the echo's conclusion, the ECG read itself.
const REPORT_KIND = {
  Radiology: ["Radiology report", "rad"], ECG: ["ECG report", "ecg"], Echo: ["Echo report", "echo"],
  Physician: ["Physician note", "phys"], Consult: ["Consult note", "phys"],
  Nursing: ["Nursing note", "nurs"], "Nursing/other": ["Nursing note", "nurs"],
  Respiratory: ["Respiratory note", "resp"],
};
// MIMIC radiology reports keep their print page breaks: "(Over)", the repeated
// header, reason and "FINAL REPORT", then "(Cont)" - in 71 of 424 test-split
// reports. Joined back up for reading; the record itself is untouched.
const joinPages = (text) => String(text || "").replace(/\(Over\)[\s\S]*?\(Cont\)/g, " ");

function keyLine(record) {
  const text = joinPages(record.text);
  if (String(record.name || "").trim() === "ECG") {
    return ["", text.replace(/TRACING #\d+/gi, "").replace(/\s+/g, " ").trim().slice(0, 280)];
  }
  for (const [head, label] of [["IMPRESSION", "Impression"], ["Conclusions?", "Conclusion"],
    ["Assessment and Plan", "Assessment"]]) {
    const found = text.match(new RegExp(`^\\s*${head}\\s*:\\s*([\\s\\S]*?)(?=\\n[ \\t]*\\n[ \\t]*\\n|\\n\\s*[A-Z][A-Za-z /]{3,40}:|(?![\\s\\S]))`, "mi"));
    if (found && found[1].trim()) {
      // Whole, however long: the impression is the part a clinician reads first.
      // Numbered findings each start a line. Only a physician's assessment and
      // plan, which can run for pages, is shortened here - the note is below it.
      const body = found[1].replace(/\s+/g, " ").trim()
        .replace(/\s(?=\d{1,2}\.\s+[A-Z])/g, "\n");
      return [label, label === "Assessment" && body.length > 600 ? body.slice(0, 598) + "\u2026" : body];
    }
  }
  return ["", ""];
}

function noteCard(record, earlier = []) {
  if (record.pending) {
    // A study whose report had not come back by the edge (agent_records): that it was
    // done is known, what it showed is not.
    const [kindLabel, kind] = REPORT_KIND[String(record.name || "").trim()] || ["Report", "misc"];
    return `<div class="item g-note" data-record="${esc(record.id)}">${icon("note")}
      <div class="body"><div class="note-card kind-${kind}">
        <div class="nh"><span class="kind">${esc(kindLabel)}</span>
          <span class="nm">${esc(record.description || "")}</span>
          <span class="badge later">report pending</span>
          <span class="at">${hhmm(record.t)}</span></div>
        <p class="key">Study done; its report had not come back by now.</p>
      </div></div></div>`;
  }
  const open = S.openNotes.has(record.id);
  const showEarlier = S.openNotes.has(`saves:${record.id}`);
  const badge = record.availability_basis === "prior_admission_end_of_chartdate"
    ? '<span class="badge prior">prior admission</span>'
    : record.known ? '<span class="badge">known by decision time</span>'
      : '<span class="badge later">filed later</span>';
  const category = String(record.name || "").trim();
  const [kindLabel, kind] = REPORT_KIND[category] || [category || "Note", "misc"];
  const [keyLabel, key] = keyLine(record);
  // A short report (most ECG reads) is its own key sentence: shown once.
  const whole = !!key && joinPages(record.text).replace(/TRACING #\d+/gi, "")
    .replace(/\s+/g, " ").trim() === key;
  return `<div class="item g-note" data-record="${esc(record.id)}">${icon("note")}
    <div class="body"><div class="note-card kind-${kind}">
      <div class="nh"><span class="kind">${esc(kindLabel)}</span>
        <span class="nm">${esc(record.description || "")}</span>${badge}
        ${earlier.length ? `<span class="saves" title="Each save is its own row in MIMIC-III; this card shows the latest one filed so far">saved ${
          earlier.length + 1} times · latest ${hhmm(record.a ?? record.t)}</span>` : ""}
        <span class="at">${hhmm(record.t)}</span></div>
      ${key ? `<p class="key">${keyLabel ? `<b>${esc(keyLabel)}</b>` : ""}${noteText(key)}</p>` : ""}
      ${whole ? "" : `<div class="txt${open ? " all" : ""}">${noteText(joinPages(record.text))}</div>
      <button class="batch flush" data-note="${esc(record.id)}">
        ${open ? "Collapse" : "Read whole note"}</button>`}
      ${earlier.length ? `<button class="batch flush saves-toggle" data-note="saves:${esc(record.id)}">
        ${showEarlier ? "Hide" : "Show"} the ${earlier.length} earlier save${earlier.length === 1 ? "" : "s"}</button>
        ${showEarlier ? earlier.slice().reverse().map((e) => `<div class="save-old" data-record="${esc(e.id)}">
          <p class="save-when">Save filed ${hhmm(e.a ?? e.t)}</p>
          <div class="txt all">${noteText(joinPages(e.text))}</div></div>`).join("") : ""}` : ""}
    </div></div></div>`;
}

// ---------------------------------------------------------------------------
// the two questions
// ---------------------------------------------------------------------------
// RealICU asked its physicians one thing per window: the overall direction,
// s_t in {improving, stable, deteriorating}. `insufficient_data` appears only in
// the authors' LLM prompts, and their scoring excludes it from
// PRIMARY_STATUS_LABELS. So the physician here has the same three options and
// no escape; the per-system labels are the models' working, not a question.
const DIRECTIONS = [["improving", "Improving"], ["stable", "Stable"],
                    ["deteriorating", "Deteriorating"]];

// --oracle-validation (2026-11-11; in the first window and in the how-to-review): the important part of the
// instructions the model behind the suggestion received, word for word (contract.oracle_task; the server sends it
// only when the set was labelled with exactly that prompt). The highlights and the notes under a quote are the
// console's own.
function markPhrases(text, marks) {
  let html = esc(text);
  for (const m of marks || []) html = html.split(esc(m)).join(`<mark class="ot-key">${esc(m)}</mark>`);
  return html;
}

function taskQuote(section) {
  if (section.layout !== "lines") return `<p>${markPhrases(section.text, section.marks)}</p>`;
  const blocks = [];
  for (const line of section.text.split("\n")) {
    if (line.startsWith("- ")) {
      if (!Array.isArray(blocks[blocks.length - 1])) blocks.push([]);
      blocks[blocks.length - 1].push(line.slice(2));
    } else blocks.push(line);
  }
  const item = (line) => {                         // "stable: no meaningful change" -> term in bold
    const cut = line.indexOf(": ");
    return cut > 0 && cut < 30 ? `<b>${esc(line.slice(0, cut + 1))}</b> ${markPhrases(line.slice(cut + 2), section.marks)}`
      : markPhrases(line, section.marks);
  };
  return blocks.map((b) => Array.isArray(b) ? `<ul>${b.map((l) => `<li>${item(l)}</li>`).join("")}</ul>`
    : `<p>${markPhrases(b, section.marks)}</p>`).join("");
}

function oracleTaskHtml({ first = false } = {}) {
  const t = S.ovTask;
  if (!t) return "";
  const what = S.ovTaskView === "evidence" ? "The records picked out above each question come"
    : "The suggestion above each question comes";
  return `<section class="otask" aria-label="What the model was asked">
    <h3 class="otask-title">What the model was asked</h3>
    <p class="otask-lede">${what} from a model that read the whole stay and was given these instructions.
      Its question 1A is your question.${first ? " This stays under <b>How to review</b>, top right." : ""}</p>
    ${t.sections.map((s) => `<div class="otask-sec"><h4>${esc(s.heading)}</h4>
      <blockquote class="otask-quote">${taskQuote(s)}</blockquote>
      ${s.note ? `<p class="otask-note">${esc(s.note)}</p>` : ""}</div>`).join("")}
  </section>`;
}

// What each label means, verbatim from RealICU section 1A via the server's
// label_definitions - the text the Oracle and the blinded agent receive. The
// console adds nothing of its own to it.
const defOf = (label) => (S.defs && S.defs.labels[label]) || "";
const measuresOf = (domain) => (S.defs && S.defs.domains[domain]
  ? S.defs.domains[domain].measures : "");

function renderDefinitions() {
  const box = $("help-definitions");
  if (box && S.ovTask) { box.innerHTML = oracleTaskHtml(); return; }
  if (!box || !S.defs) return;
  const d = S.defs;
  const words = { improving: "Improving", stable: "Stable", deteriorating: "Deteriorating" };
  const system = { hemodynamic: "Haemodynamics", respiratory: "Respiratory",
                   renal_metabolic: "Renal / metabolic", neurological: "Neurology" };
  // 1B's three rules are its bullet lines, verbatim.
  const rules = String(d.realicu_1b || "").split("\n")
    .filter((l) => l.trim().startsWith("- ")).map((l) => l.trim().slice(2));
  box.innerHTML = `
    <h3 class="help-h">${S.askProblems ? "1 &middot; " : ""}How is the patient changing?</h3>
    <dl class="help-dl">${(d.physician_statuses || ["improving", "stable", "deteriorating"])
      .map((k) => `<dt>${esc(words[k])}</dt><dd>${esc(d.labels[k])}</dd>`).join("")}</dl>
    <p>Judge across the four systems:
      ${Object.entries(d.domains).map(([k, v]) =>
        `<b>${esc(system[k] || v.name)}</b> (${esc(v.measures)})`).join("; ")}.</p>
    <p class="help-nuance">${d.nuances.map(esc).join(" ")}</p>
    ${S.askProblems ? `<h3 class="help-h">2 &middot; Which acute problems are present?</h3>
    <ul class="help-notes">${rules.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : ""}
    <p class="help-src">RealICU&rsquo;s wording, word for word &mdash; the same text the
      hindsight Oracle and the blinded agent receive.</p>`;
  if (S.askProblems) {
    $("help-answer").innerHTML = `<b>Answer two questions</b> for that half hour: how the
      patient is changing, and which acute problems or imminent risks are present.`;
  }
}

// --oracle-validation, key findings v6 (2026-11-09): under each answer one or two points for it, written from the
// record up to the end of the half hour; a point opens the first record it rests on. Shown in both conditions of
// the crossover.
function optionReasons(args) {
  if (!args) return "";
  const sentence = (x) => { const t = String(x || "").trim(); return !t ? "" : /[.!?…]$/.test(t) ? t : t + "."; };
  const rows = DIRECTIONS.filter(([value]) => (args[value] || []).length).map(([value, text]) =>
    `<div class="oreason is-${value}"><span class="oreason-opt">${esc(text)}</span><ul>${args[value].map((a) =>
      `<li><span class="kf-s" ${(a.evidence_ids || []).length ? `data-find="${esc(a.evidence_ids[0])}"
        title="${esc(a.evidence_ids.length)} record(s) · click to open the first"` : ""}>${
        esc([sentence(a.point), sentence(a.because)].filter(Boolean).join(" "))}</span></li>`).join("")}</ul></div>`);
  return rows.length ? `<div class="oreasons"><p class="oreasons-head">What speaks for each answer
    <span>from the record up to the end of this half hour</span></p>${rows.join("")}</div>` : "";
}

function renderForm() {
  const review = S.review;
  const answer = review.patient_status;
  $("direction-choice").innerHTML = `<div class="dopts">${DIRECTIONS.map(([value, text]) =>
      `<label class="dopt is-${value}${answer.label === value ? " on" : ""}"
        title="${esc(text)}: ${esc(defOf(value))}">
        <input type="radio" name="direction" value="${value}"
          ${answer.label === value ? "checked" : ""}><span>${text}</span></label>`).join("")}</div>
    ${optionReasons((SUPPORT() || {}).arguments)}
    <input type="text" class="drat" id="direction-why" maxlength="4000"
      value="${esc(answer.rationale || "")}" placeholder="Why (optional)">`;
  const v = VAL(), view = (SUPPORT() || {}).view;
  $("q-direction-hint").textContent = v && v.arm === "PA"
      ? "The agent's assessment of the same half hour is above; the answer is yours. "
        + "Hover an option for its definition."
      : view === "suggestion"
      ? "The suggested answer is preselected; keep it or choose another. "
        + "Hover an option for its definition."
      : view === "findings"
      ? "No suggestion for this half hour: nothing is preselected, the direction is yours. "
        + "Hover an option for its definition."
      : "One direction, judged across haemodynamics, respiratory, renal/metabolic and "
        + "neurology. Hover an option for its definition.";
  if (S.askTc) {
    const tc = review.time_critical;
    $("tc-choice").innerHTML = `<div class="dopts tc-opts">${[["yes", "Yes"], ["no", "No"]].map(([value, text]) =>
        `<label class="dopt is-tc-${value}${tc.label === value ? " on" : ""}"
          title="${esc((S.defs && S.defs.time_critical_1c) || "")}">
          <input type="radio" name="tc" value="${value}"
            ${tc.label === value ? "checked" : ""}><span>${text}</span></label>`).join("")}</div>
      <input type="text" class="drat" id="tc-why" maxlength="4000"
        value="${esc(tc.rationale || "")}" placeholder="Why (optional)">`;
    $("q-tc-hint").textContent = view === "suggestion"
      ? "The suggested answer is preselected; keep it or choose another. Hover an option for "
        + "the full definition."
      : "An action that should start within the next hour because delay would plausibly worsen "
        + "the outcome, and is not already under way at an adequate level. Hover an option for "
        + "the full definition.";
  }
  // Reopened to correct: saving appends a new revision and goes back to where the
  // physician had got to.
  $("save").innerHTML = OV() && S.revision > 0 ? "Save the correction →" : "Save &amp; next half hour →";
  for (const input of document.querySelectorAll('input[name=problem_state]')) {
    input.checked = input.value === S.problemChoice;
  }
  $("problem-editor").hidden = S.problemChoice !== "present";
  $("problem-list").innerHTML = review.acute_problems.map((p, i) =>
    `<div class="prow" data-problem="${i}">
      <div class="ph"><span class="pn">${esc(p.problem_name)}</span>
        <button class="del" data-drop="${i}" title="Remove">×</button></div>
      <input type="text" class="prat" data-rationale="${i}" maxlength="4000"
        value="${esc(p.rationale || "")}" placeholder="Why (optional)">
    </div>`).join("");
  $("save-state").textContent = S.dirty ? "Unsaved" : (S.revision ? "Saved" : "Not saved");
  $("save-state").className = "save-state " + (S.dirty ? "dirty" : S.revision ? "saved" : "");
  guidance();
  renderLadder();
}

function guidance() {
  const review = S.review, need = [];
  if (!review.patient_status.label) need.push("the direction");
  if (S.askTc && !review.time_critical.label) need.push("the time-critical answer");
  if (S.askProblems && S.problemChoice === null) need.push("the acute-problem answer");
  if (S.askProblems && S.problemChoice === "present" && !review.acute_problems.length) {
    need.push("at least one problem, or change the answer to none");
  }
  $("form-guidance").textContent = need.length
    ? `Still needed: ${need.join("; ")}.`
    : "Ready to save.";
  // A validation preview keeps both steps in the server's memory, so it can be
  // walked through end to end; every other preview saves nothing.
  // Developer preview (2026-11-19): nothing is saved, so the
  // button only moves on to the next half hour.
  const browse = S.inspect && S.developer && !S.validation;
  if (browse) $("save").textContent = "Next half hour \u2192 (preview, nothing saved)";
  $("save").disabled = browse ? S.index >= S.navigation.length - 1
    : need.length > 0 || (S.inspect && !S.validation);
}

// ---------------------------------------------------------------------------
// suggestions
// ---------------------------------------------------------------------------
function showSuggestions() {
  const query = $("problem-input").value.trim().toLowerCase();
  const groups = S.data.problem_suggestions;
  const used = new Set(S.review.acute_problems.map((p) => p.problem_name.toLowerCase()));
  const html = [];
  for (const [domain, items] of Object.entries(groups)) {
    const hits = items.filter((x) => !used.has(x.toLowerCase())
      && (!query || x.toLowerCase().includes(query)));
    if (!hits.length) continue;
    html.push(`<div class="grp">${esc(domain)}</div>`
      + hits.map((x) => `<button type="button" data-pick="${esc(x)}">${esc(x)}</button>`).join(""));
  }
  const menu = $("suggest-menu");
  menu.innerHTML = html.join("") ||
    `<div class="grp">No suggestion matches — your own wording is fine</div>`;
  menu.hidden = false;
}

function addProblem(name) {
  const text = (name || $("problem-input").value).trim();
  if (!text) return;
  if (S.review.acute_problems.some((p) => p.problem_name.toLowerCase() === text.toLowerCase())) {
    return toast("Already on the list");
  }
  S.review.acute_problems.push({ problem_name: text, rationale: "" });
  S.review.acute_problems_assessable = true;
  S.problemChoice = "present";
  $("problem-input").value = "";
  $("suggest-menu").hidden = true;
  S.dirty = true;
  renderForm();
  toast(`Added "${text}"`);
}

// ---------------------------------------------------------------------------
// wiring
// ---------------------------------------------------------------------------
function wire() {
  $("brief-close").addEventListener("click", () => { $("brief").hidden = true; });
  $("brief-button").addEventListener("click", () => {
    $("brief").hidden = !$("brief").hidden;
    if (!$("brief").hidden) $("brief").scrollIntoView({ block: "start" });
  });
  $("help-button").addEventListener("click", () => $("help-dialog").showModal());
  $("synopsis-button").addEventListener("click", openSynopsis);
  $("side-dock").addEventListener("click", (e) => {
    const b = e.target.closest("[data-jump]");
    if (b) jumpTo(Number(b.dataset.jump));
  });
  $("jump-todo").addEventListener("click", jumpToTodo);
  $("orders-button").addEventListener("click", () => openOverview("orders"));
  $("sw-oracle").addEventListener("click", () => setSwitch("oracle", !S.show.oracle));
  $("sw-agent").addEventListener("click", () => setSwitch("agent", !S.show.agent));
  $("sw-ml").addEventListener("click", () => setSwitch("ml", !S.show.ml));
  $("sw-phys").addEventListener("click", () => setSwitch("phys", !S.show.phys));
  $("sw-tool").addEventListener("click", () => setSwitch("tool", !S.show.tool));
  $("sw-latest").addEventListener("click", () => setLatest(!S.latestOnly));
  wireOverview();
  // Deep link, so a window's agent run can be opened straight from a note or a
  // bug report: #i=7&dev=1. It turns the agent switch on, because it is on.
  if (S.developer
      && new URLSearchParams(location.hash.replace(/^#/, "")).get("dev") === "1") {
    openDeveloper();
  }
  for (const button of document.querySelectorAll(".close-dialog")) {
    button.addEventListener("click", (e) => e.target.closest("dialog").close());
  }
  $("patient-select").addEventListener("change", (e) => {
    const [run, alias] = e.target.value.split("::");
    if (run && run !== S.currentRun) return switchTo(run, alias);
    const next = S.navigation.find((n) => n.alias === alias && !n.reviewed)
      || S.navigation.find((n) => n.alias === alias);
    if (next) {
      if (S.dirty && !window.confirm("This window has unsaved answers. Leave it?")) {
        renderPatientPicker(); return;
      }
      setPanel(false, { quiet: true });
      loadCase(next.index).then(() => window.scrollTo({ top: 0 }));
    }
  });

  $("direction-choice").addEventListener("change", (e) => {
    if (e.target.name !== "direction") return;
    S.review.patient_status.label = e.target.value;
    S.dirty = true; renderForm();
  });
  $("tc-choice").addEventListener("change", (e) => {
    if (e.target.name !== "tc") return;
    S.review.time_critical.label = e.target.value;
    S.dirty = true; renderForm();
  });
  $("tc-choice").addEventListener("input", (e) => {
    if (e.target.id !== "tc-why") return;
    S.review.time_critical.rationale = e.target.value;
    S.dirty = true;
  });
  $("direction-choice").addEventListener("input", (e) => {
    if (e.target.id !== "direction-why") return;
    S.review.patient_status.rationale = e.target.value;
    S.dirty = true;
  });
  document.querySelector(".problem-choice").addEventListener("change", (e) => {
    const value = e.target.value;
    S.problemChoice = value;
    S.review.acute_problems_assessable = value !== "unassessable";
    if (value !== "present") S.review.acute_problems = [];
    S.dirty = true; renderForm();
    if (value === "present") $("problem-input").focus();
  });

  // one delegated click handler for the whole form region
  document.querySelector("#review-form").addEventListener("click", (e) => {
    const fold = e.target.closest("[data-evidence]");
    if (fold) {
      e.preventDefault();
      const key = fold.dataset.evidence;
      S.openEvidence.has(key) ? S.openEvidence.delete(key) : S.openEvidence.add(key);
      return renderAiPanel();
    }
    const find = e.target.closest("[data-find]");
    if (find) {
      e.preventDefault();
      return revealRecord(find.dataset.find);
    }
    const drop = e.target.closest("[data-drop]");
    if (drop) {
      e.preventDefault();
      S.review.acute_problems.splice(Number(drop.dataset.drop), 1);
      S.dirty = true; renderForm(); return;
    }
    const pick = e.target.closest("[data-pick]");
    if (pick) { e.preventDefault(); addProblem(pick.dataset.pick); return; }
    if (e.target.closest("#add-problem")) { e.preventDefault(); addProblem(); }
  });
  document.querySelector("#review-form").addEventListener("input", (e) => {
    const rationale = e.target.closest("[data-rationale]");
    if (rationale) {
      S.review.acute_problems[Number(rationale.dataset.rationale)].rationale = e.target.value;
      S.dirty = true;
    }
  });
  $("problem-input").addEventListener("focus", showSuggestions);
  $("problem-input").addEventListener("input", showSuggestions);
  $("problem-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); addProblem(); }
    if (e.key === "Escape") $("suggest-menu").hidden = true;
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest(".suggest")) $("suggest-menu").hidden = true;
  });

  $("counter").addEventListener("click", (e) => {
    const step = e.target.closest("[data-patient]");
    if (!step) return;
    if (S.dirty && !window.confirm("This window has unsaved answers. Leave it?")) return;
    setPanel(false, { quiet: true });
    loadCase(Number(step.dataset.patient)).then(() => window.scrollTo({ top: 0 }));
  });
  $("strip-rail").addEventListener("click", (e) => {
    const go = e.target.closest("[data-goto]");
    if (go) return openReview(Number(go.dataset.goto));
    // Oracle check: anywhere else on the rail brings that time into the timeline
    const grid = S.data && S.data.ladder;
    if (!chartsApart() || !grid || !grid.length) return;
    const box = $("strip-rail").getBoundingClientRect();
    const t0 = grid[0].start_min, t1 = grid[grid.length - 1].end_min;
    scrollTimelineTo(t0 + Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)) * (t1 - t0));
  });
  // the names are laid out in pixels
  let resizing = null;
  window.addEventListener("resize", () => {
    window.clearTimeout(resizing);
    resizing = window.setTimeout(() => { if (S.data) renderStrip(); }, 150);
  });
  $("strip-events").addEventListener("click", (e) => {
    const chip = e.target.closest("[data-ms]");
    const m = chip && S.milestones ? S.milestones[Number(chip.dataset.ms)] : null;
    if (m && m.record) revealRecord(m.record);
  });
  $("close-review").addEventListener("click", () => {
    if (S.dirty && !window.confirm("This window has unsaved answers. Close anyway?")) return;
    setPanel(false);
  });

  // one delegated click handler for the whole ladder
  $("ladder").addEventListener("click", (e) => {
    const jump = e.target.closest("[data-ov-open]");
    if (jump) {
      return openOverview(jump.dataset.ovOpen, Number(jump.dataset.ovAt), jump.dataset.ovSection);
    }
    const goto = e.target.closest("[data-goto]");
    if (goto) return openReview(Number(goto.dataset.goto));
    const open = e.target.closest("[data-open]");
    if (open) { S.collapsed.delete(open.dataset.open); return renderLadder(); }
    const note = e.target.closest("[data-note]");
    if (note) {
      const id = note.dataset.note;
      S.openNotes.has(id) ? S.openNotes.delete(id) : S.openNotes.add(id);
      return renderLadder();
    }
    const head = e.target.closest(".whead");
    if (head) {
      const rung = head.closest(".rung");
      if (rung && rung.dataset.window) {
        S.collapsed.has(rung.dataset.window)
          ? S.collapsed.delete(rung.dataset.window)
          : S.collapsed.add(rung.dataset.window);
        renderLadder();
      }
    }
  });

  $("review-form").addEventListener("submit", submit);
  // Inspection only: `#problems=1` opens the problem editor with the suggestion
  // menu showing, so the render can be checked headlessly.
  if (new URLSearchParams(location.hash.replace(/^#/, "")).get("problems") === "1") {
    S.problemChoice = "present";
    S.review.acute_problems_assessable = true;
    renderForm();
    showSuggestions();
  }
  window.addEventListener("beforeunload", (e) => {
    if (S.dirty) { e.preventDefault(); e.returnValue = ""; }
  });
}

// "show in timeline" from a folded evidence list: open the window that holds
// the record, expand it, and scroll to it - without changing which window is
// under review, and without the ladder snapping back.
function revealRecord(id) {
  const record = S.data.records.find((r) => r.id === id);
  if (!record) return toast("That record is not in this payload");
  // Oracle check: a chart's record is not in the timeline; open its window at it
  if (inChart(record)) return openOverview(chartFor(record), record.t);
  const holder = record.t == null ? null
    : S.data.ladder.find((w) => record.t >= w.start_min && record.t < w.end_min);
  if (holder) S.collapsed.delete(holder.window_id);
  if (record.type === "note") S.openNotes.add(id);
  renderLadder();
  let node = document.querySelector(`[data-record="${CSS.escape(id)}"]`);
  if (!node && record.type === "note") {
    // An earlier save of a note: unfold the saves under its latest one.
    const same = (r) => r.type === "note" && r.t === record.t
      && String(r.name || "").trim() === String(record.name || "").trim()
      && String(r.description || "").trim() === String(record.description || "").trim();
    const saves = S.data.records.filter(same).sort((a, b) => (a.a ?? a.t) - (b.a ?? b.t));
    if (saves.length) {
      S.openNotes.add(`saves:${saves[saves.length - 1].id}`);
      renderLadder();
      node = document.querySelector(`[data-record="${CSS.escape(id)}"]`);
    }
  }
  if (!node) return toast("That record sits outside the windows shown");
  node.scrollIntoView({ block: "center" });
  holdInView(() => document.querySelector(`[data-record="${CSS.escape(id)}"]`));
  const card = node.closest(".item") || node;
  card.classList.add("flash");
  window.setTimeout(() => card.classList.remove("flash"), 1600);
}

function guardedLoad(index) {
  if (S.dirty && !window.confirm("This window has unsaved answers. Leave it?")) return;
  loadCase(index);
}

// Show or hide the assessment. The timeline takes the full width while it is
// closed and narrows beside it while it is open.
function setPanel(open, { quiet = false } = {}) {
  S.panelOpen = !!open;
  $("assessment-pane").hidden = !S.panelOpen;
  $("workspace").classList.toggle("reviewing", S.panelOpen);
  $("how-to").hidden = S.panelOpen;
  anchorPanel();
  renderJump();
  if (quiet) return;
  S.scrolledFor = null;          // bring the window now under review into view
  renderLadder();
  renderJump();
  if (S.panelOpen && window.matchMedia("(max-width: 760px)").matches) {
    $("assessment-pane").scrollIntoView({ block: "start" });
  }
}

// "Review this window": load it if it is not the current one, then open.
async function openReview(index) {
  if (S.validation && index !== S.index) {
    return toast("Half hours are assessed in order; a finished one stays locked");
  }
  if (ovLocked(index)) {
    return toast("Half hours are answered in time order: this one opens once the ones before it are answered");
  }
  if (index !== S.index) {
    if (S.dirty && !window.confirm("This window has unsaved answers. Leave it?")) return;
    await loadCase(index);
  }
  setPanel(true);
}

async function submitValidation() {
  const v = VAL();
  const response = await fetch("/submit", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Review-Token": S.token },
    body: JSON.stringify({
      index: S.index, step: v.step,
      agent_trace_opened: v.step === "aided" && S.traceOpened,
      review: { patient_status: { label: S.review.patient_status.label,
                                  rationale: S.review.patient_status.rationale } },
    }),
  });
  const result = await response.json();
  if (!response.ok) { $("save").disabled = false; return fail(result.error); }
  S.dirty = false; S.navigation = result.navigation;
  if (result.done) return showValidationDone();
  await goNext(result.next_index);
}

// ---------------------------------------------------------------------------
// moving on: "Save & next half hour" should look like what it is
//
// 2026-09-24: the next half hour of the same patient unfolds below - the
// newly visible half hours slide in and the page glides down to the one under
// assessment, so it is obvious the record went on and the patient is the same.
// A new patient starts at the very top, with the assessment closed and a
// "New patient" banner; a new block's start screen comes first. With reduced
// motion set, the page jumps instead.
// ---------------------------------------------------------------------------
const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

async function goNext(index) {
  const prev = S.data ? { alias: S.data.patient.alias, end: S.data.window.end_min } : null;
  const nav = S.navigation[index] || {};
  const same = !!prev && nav.alias === prev.alias;
  if (same) S.scrolledFor = nav.window_id;       // scrolled below, smoothly
  else setPanel(false, { quiet: true });          // read the new patient from the top
  await loadCase(index);
  if (!prev) return;
  const behavior = reduceMotion() ? "auto" : "smooth";
  if (same) {
    const fresh = [...$("ladder").querySelectorAll(".rung[data-window]")].filter((r) => {
      const w = S.data.ladder.find((x) => x.window_id === r.dataset.window);
      return w && w.start_min >= prev.end;
    });
    // Slow on purpose: each newly visible half hour
    // takes 1.4 s to arrive, a quarter second after the one before it.
    fresh.forEach((r, i) => {
      r.style.animationDelay = `${Math.min(i, 14) * 250}ms`;
      r.classList.add("fresh-rung");
    });
    toast(`${S.note ? `${S.note} · ` : ""}Same patient · ${spanText(S.data.window.end_min - prev.end)} later${
      fresh.length > 1 ? " · the record goes on below" : ""}`, 6000);
    S.note = "";
    const here = $("ladder").querySelector(".rung.here");
    // The page then glides down over three and a half seconds - the browser's
    // own smooth scroll is too quick to follow - once the first rows have begun.
    if (here) {
      window.setTimeout(() => {
        const target = window.scrollY + here.getBoundingClientRect().top
          - (parseFloat(getComputedStyle(here).scrollMarginTop) || 90);
        if (reduceMotion()) window.scrollTo(0, target);
        else glideTo(target, 3500);
      }, 700);
    }
    return;
  }
  window.scrollTo({ top: 0, behavior });
  if (S.note) { toast(S.note, 4000); S.note = ""; }
  // A new block opens with its start screen; the banner follows once it closes.
  if ($("part-dialog").open) S.bannerAfterIntro = true;
  else announcePatient();
}

function announcePatient() {
  const v = PROGRESS(), box = $("new-patient");
  box.innerHTML = `<span>New patient</span><b>${esc(S.data.patient.alias)}</b>${
    v && v.part && !v.practice ? `<small>${esc(v.part.label)} · patient ${v.part.patient} of ${
      v.part.patients}</small>` : ""}`;
  box.classList.remove("show");
  box.hidden = false;
  void box.offsetWidth;                            // restart the animation
  box.classList.add("show");
  window.clearTimeout(S.bannerTimer);
  S.bannerTimer = window.setTimeout(() => { box.hidden = true; }, 2300);
  const card = $("admission");
  if (card && !card.hidden) {
    card.classList.remove("glow");
    void card.offsetWidth;
    card.classList.add("glow");
  }
}

async function submit(event) {
  event.preventDefault();
  if (S.inspect && S.developer && !S.validation) { await jumpTo(S.index + 1); return; }
  $("save").disabled = true;
  if (S.validation) return submitValidation();
  const body = {
    index: S.index, expected_revision: S.revision,
    shown_hindsight_labels: S.developer && S.shown.oracle.has(DEV_KEY()),
    shown_agent_assessment: S.developer && S.shown.agent.has(DEV_KEY()),
    shown_ml_model: S.developer && S.shown.ml.has(DEV_KEY()),
    shown_physician_answers: S.developer && S.shown.phys.has(DEV_KEY()),
    shown_tool_variants: S.developer && S.shown.tool.has(DEV_KEY()),
    review: {
      patient_status: { label: S.review.patient_status.label,
                        rationale: S.review.patient_status.rationale },
      ...(S.askTc ? { time_critical: { label: S.review.time_critical.label,
                                       rationale: S.review.time_critical.rationale } } : {}),
      ...(S.askProblems ? {
        acute_problems_assessable: S.review.acute_problems_assessable,
        acute_problems: S.review.acute_problems.map((p) => ({
          problem_name: p.problem_name, rationale: p.rationale,
        })),
      } : {}),
    },
  };
  const response = await fetch("/submit", {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Review-Token": S.token },
    body: JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) { $("save").disabled = false; return fail(result.error); }
  S.dirty = false; S.revision = result.revision; S.navigation = result.navigation;
  $("saved-message").textContent = "Saved.";
  // said by goNext, whose own toast would otherwise replace it
  S.note = OV() && result.revision > 1 ? "Correction saved · back to where you were" : "";
  // The first half hour without an answer: in an Oracle check, the next in time order.
  const next = S.navigation.find((n) => !n.reviewed);
  if (next) goNext(next.index);
  else { renderHeader(); renderForm(); toast("Every window reviewed"); }
}

function fail(message) {
  const box = $("error");
  box.textContent = message || "Something went wrong.";
  box.hidden = false;
  window.setTimeout(() => { box.hidden = true; }, 9000);
}

let toastTimer = null;
// Scroll the page to y over ``ms``, easing in and out; a wheel or key stops it.
function glideTo(y, ms) {
  const from = window.scrollY, dist = y - from, start = performance.now();
  let stopped = false;
  const stop = () => { stopped = true; };
  window.addEventListener("wheel", stop, { once: true, passive: true });
  window.addEventListener("keydown", stop, { once: true });
  const step = (now) => {
    if (stopped) return;
    const k = Math.min(1, (now - start) / ms);
    const ease = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
    window.scrollTo(0, from + dist * ease);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function toast(message, ms = 2600) {
  const box = $("toast");
  box.textContent = message;
  box.hidden = false;
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => { box.hidden = true; }, ms);
}

// ---------------------------------------------------------------------------
// overview: every vital sign as a chart, every lab as a cumulative table
//
// Drawn only from the records already on the page. In validation that is the
// record up to the window edge and nothing after it; in the other modes it is
// the whole stay, with the decision time marked and everything after it shaded
// as hindsight. Vitals in bedside-monitor colours on a dark panel; labs the way
// a cumulative report reads - analytes down, draw times across, the lab's own
// reference range beside each name.
// ---------------------------------------------------------------------------
const OVERVIEW_STORE = "icu_gold_overview";
const num = (v) => { const n = Number(v); return v !== "" && v != null && Number.isFinite(n) ? n : null; };
// Hours:minutes from ICU admission, never rounded to days: a column header.
const clock = (min) => {
  const neg = min < 0, a = Math.abs(Math.round(min));
  return `${neg ? "-" : ""}${Math.floor(a / 60)}:${String(a % 60).padStart(2, "0")}`;
};

function overviewState() {
  if (!S.ov) {
    let kept = {};
    try { kept = JSON.parse(localStorage.getItem(OVERVIEW_STORE) || "{}"); } catch (e) { /* fine */ }
    S.ov = { tab: ["labs", "record", "orders"].includes(kept.tab) ? kept.tab : "vitals",
             range: ["6", "24", "all", "mon"].includes(kept.range) ? kept.range : "all",
             span: REC_SPANS.includes(kept.span) ? kept.span : REC_SPAN_DEFAULT,
             charts: [] };
  }
  return S.ov;
}

function openOverview(tab, at, section) {
  const ov = overviewState();
  if (tab) ov.tab = tab;
  ov.section = section || null;
  ov.focus = Number.isFinite(at) ? at : null;
  // A reading older than the chosen range would open on charts without it.
  const span = { 6: 360, 24: 1440, mon: 360 }[ov.range];
  if (ov.focus != null && span && ov.focus < S.data.window.end_min - span) ov.range = "all";
  const p = S.data.patient, cut = S.data.window.end_min;
  $("ov-title").textContent = chartsApart() ? `${OV_VIEW_TITLE[ov.tab]} · ${p.alias}`
    : `Vitals & labs · ${p.alias}`;
  $("ov-sub").textContent = S.validation
    ? `The record up to ${clock(cut)}, the end of the half hour under assessment — nothing after it.`
    : ov.tab === "vitals" && ov.range === "mon"
    ? `The bedside monitor up to ${clock(cut)}, the end of the half hour under assessment. The other views show `
      + "the whole stay as charted, with everything after it as hindsight."
    : `The whole stay as charted. The dashed line is the decision time (${clock(cut)}); `
      + "everything to the right of it is hindsight.";
  $("overview-dialog").showModal();
  renderOverview();
  // showModal focuses the first tab, whose focus ring then read as "Vitals selected"
  // under any other tab; the ring belongs on the tab that is open
  const open = document.querySelector("[data-ov-tab].on");
  if (open) open.focus({ preventScroll: true });
}

// Oracle check: each window is named after the one view it holds
const OV_VIEW_TITLE = { vitals: "Vitals", labs: "Labs", record: "Record", orders: "Orders" };

function renderOverview() {
  const ov = overviewState();
  // Orders exist only in the validation view (the agent's order list); in a hindsight
  // view the tab would only say so, so it is not offered there (2026-11-02).
  document.querySelector('[data-ov-tab="orders"]').hidden = !S.data.orders;
  if (ov.tab === "orders" && !S.data.orders) ov.tab = "vitals";
  for (const b of document.querySelectorAll("[data-ov-tab]")) {
    b.classList.toggle("on", b.dataset.ovTab === ov.tab);
    b.setAttribute("aria-selected", String(b.dataset.ovTab === ov.tab));
  }
  for (const b of document.querySelectorAll("[data-ov-range]")) {
    b.classList.toggle("on", b.dataset.ovRange === ov.range);
  }
  $("ov-range").hidden = ov.tab !== "vitals";
  for (const b of document.querySelectorAll("[data-rec-span]")) {
    b.classList.toggle("on", b.dataset.recSpan === ov.span);
  }
  $("rec-range").hidden = ov.tab !== "record";
  $("ov-body").classList.toggle("is-record", ov.tab === "record");
  try { localStorage.setItem(OVERVIEW_STORE, JSON.stringify({ tab: ov.tab, range: ov.range, span: ov.span })); }
  catch (e) { /* fine */ }
  if (ov.tab === "labs") {
    $("ov-body").innerHTML = labTable();
    const wrap = $("ov-body").querySelector(".lab-wrap");
    const focus = wrap && wrap.querySelector("th.focus");
    const edge = wrap && wrap.querySelector("th.at-edge");
    // Open at the draw the reader came from, centred; otherwise at the window
    // edge, its column at the right of the view.
    if (focus) wrap.scrollLeft = Math.max(0, focus.offsetLeft - (wrap.clientWidth + 300) / 2);
    else if (edge) wrap.scrollLeft = Math.max(0, edge.offsetLeft + edge.offsetWidth - wrap.clientWidth + 8);
    return applyInView();
  }
  if (ov.tab === "record") {
    $("ov-body").innerHTML = recordPanel();
    placeRecord();
    return applyInView();
  }
  if (ov.tab === "orders") {
    $("ov-body").innerHTML = ordersPanel();
    return;
  }
  $("ov-body").innerHTML = vitalPanel();
  drawSparks();
}

// ---------------------------------------------------------------------------
// where the reader is (Oracle check, 2026-11-07)
//
// The half hours on screen in the timeline: a bracket on the strip's rail and the times
// beside "Reviewing" (the Record's grey band and the underlined Labs columns were
// dropped on 2026-11-09). Updated as the page scrolls, once a frame at most.
// ---------------------------------------------------------------------------
function timelineInView() {
  const root = document.documentElement.style;
  const top = (parseFloat(root.getPropertyValue("--topbar-h")) || 64)
    + (parseFloat(root.getPropertyValue("--strip-h")) || 0);
  const bottom = window.innerHeight;
  let from = null, to = null;
  for (const el of $("ladder").querySelectorAll("[data-from]")) {
    const box = el.getBoundingClientRect();
    if (box.bottom <= top || box.top >= bottom) continue;
    const a = Number(el.dataset.from), b = Number(el.dataset.to);
    if (from == null || a < from) from = a;
    if (to == null || b > to) to = b;
  }
  return from == null ? null : [from, to];
}

function applyInView() {
  const grid = S.data && S.data.ladder;
  if (!chartsApart() || !grid || !grid.length) { $("strip-view").innerHTML = ""; return; }
  const span = timelineInView();
  const t0 = grid[0].start_min, t1 = grid[grid.length - 1].end_min, total = Math.max(1, t1 - t0);
  const pct = (t) => ((Math.min(Math.max(t, t0), t1) - t0) / total) * 100;
  const box = $("strip-rail").querySelector(".viewport");
  if (box) {
    box.hidden = !span;
    if (span) {
      box.style.left = `${pct(span[0])}%`;
      box.style.width = `${Math.max(0.6, pct(span[1]) - pct(span[0]))}%`;
    }
  }
  $("strip-view").innerHTML = span ? `In view <b>${hhmm(span[0])}–${hhmm(span[1])}</b>` : "";
  // The Record and Labs windows no longer mark this stretch (2026-11-09:
  // unexplained grey/underline beside the half hour); only the strip rail does.
}

let inViewFrame = 0;
window.addEventListener("scroll", () => {
  if (inViewFrame || !chartsApart()) return;
  inViewFrame = requestAnimationFrame(() => { inViewFrame = 0; applyInView(); });
}, { passive: true });

// ---------------------------------------------------------------------------
// "First to review" (2026-11-08) and a fixed split (the same day). The right column is there
// from the start: until a half hour is opened it holds a card with the first half hour of this patient
// not yet reviewed (or, when all are, the next patient's), an arrow pointing where it lies; the
// assessment then takes its place, so opening one moves nothing. While a half hour is open, a button at
// the foot of that column leads back when the first to review has scrolled out of view. Stacked on a
// phone, the button floats bottom right as before.
// ---------------------------------------------------------------------------
function firstTodo() {
  const nav = S.navigation || [];
  const alias = S.data && S.data.patient ? S.data.patient.alias : null;
  const open = (n) => !n.reviewed && n.window_id && !ovLocked(n.index);
  return nav.find((n) => n.alias === alias && open(n)) || nav.find(open) || null;
}
const stackedLayout = () => window.matchMedia("(max-width: 760px)").matches;
// Where it lies from here: another patient, above, below, or on screen (the card then points left, at it).
function todoWhere(n) {
  const other = n.alias !== S.data.patient.alias;
  const rung = other ? null : document.querySelector(`.rung[data-window="${CSS.escape(n.window_id)}"]`);
  const r = rung ? rung.getBoundingClientRect() : null;
  const css = getComputedStyle(document.documentElement);
  const top = (parseFloat(css.getPropertyValue("--topbar-h")) || 64)
    + (parseFloat(css.getPropertyValue("--strip-h")) || 0);
  const seen = !!r && r.bottom > top + 20 && r.top < window.innerHeight - 60;
  const arrow = other ? "→" : !r ? "↓" : seen ? "←" : r.top < top ? "↑" : "↓";
  return { other, seen, arrow };
}
function jumpHtml(n, w) {
  return `<span class="jt-arrow" aria-hidden="true">${w.arrow}</span><span class="jt-text">${
    w.other ? "Next patient" : "First to review"}<b>${esc(w.other ? String(n.alias).split("_")[0] : `${hhmm(n.start_min)}–${hhmm(n.end_min)}`)}</b></span>`;
}
function renderJump() {
  const btn = $("jump-todo"), dock = $("side-dock");
  const n = S.data && !S.validation ? firstTodo() : null;
  const w = n ? todoWhere(n) : null;
  const wide = !stackedLayout();
  if (dock) {
    dock.hidden = !S.data || S.validation || S.panelOpen || !wide;
    if (!dock.hidden) {
      dock.innerHTML = `<p class="eyebrow">Your assessment</p>${n
        ? `<p class="sd-text">Read down the stay. The assessment opens here, beside the half hour you review.</p>
           <button type="button" class="jump-todo sd-go${w.seen ? " seen" : ""}" data-jump="${n.index}"
             title="${w.other ? "Go to the next patient" : "Go to the first half hour still to review and open it"}">${
             jumpHtml(n, w)}</button>`
        : '<p class="sd-text">Every half hour is reviewed.</p>'}`;
    }
  }
  if (!btn) return;
  // ... and never over the assessment itself, where it would cover the save button
  const box = S.panelOpen ? document.querySelector(".assess-sticky") : null;
  const r = box ? box.getBoundingClientRect() : null;
  const covers = !!r && r.top < window.innerHeight - 20 && r.bottom > window.innerHeight - 110;
  if (!n || (wide && (!S.panelOpen || w.seen || covers))) { btn.hidden = true; return; }
  btn.hidden = false;
  btn.classList.toggle("seen", w.seen);
  // in line with the right column, not the window's edge
  const edge = $("workspace").getBoundingClientRect().right;
  btn.style.right = wide ? `${Math.max(16, Math.round(document.documentElement.clientWidth - edge))}px` : "";
  btn.dataset.index = n.index;
  btn.title = w.other ? `Next patient: ${n.alias}` : "Go to the first half hour still to review";
  btn.innerHTML = jumpHtml(n, w);
}
async function jumpTo(index) {
  if (!Number.isFinite(index)) return;
  await openReview(index);
  const n = S.navigation[index];
  const rung = n && document.querySelector(`.rung[data-window="${CSS.escape(n.window_id)}"]`);
  if (rung) rung.scrollIntoView({ block: "center", behavior: reduceMotion() ? "auto" : "smooth" });
  renderJump();
}
const jumpToTodo = () => jumpTo(Number($("jump-todo").dataset.index));
window.addEventListener("resize", () => renderJump());

// The stay, start to finish, in a window over the page (2026-11-08): the synopsis as it stands at the top,
// without losing one's place.
function openSynopsis() {
  $("synopsis-dialog-body").innerHTML = `<p class="syn-dialog-head">${esc($("syn-headline").textContent)}</p>
    <div class="syn-body">${$("syn-body").innerHTML}</div>
    <p class="syn-source">${esc($("syn-source").textContent)}</p>`;
  $("synopsis-dialog").showModal();
}
let jumpFrame = 0;
window.addEventListener("scroll", () => {
  if (jumpFrame) return;
  jumpFrame = requestAnimationFrame(() => { jumpFrame = 0; renderJump(); });
}, { passive: true });

function scrollTimelineTo(t) {
  const rows = [...$("ladder").querySelectorAll("[data-from]")];
  if (!rows.length) return;
  const row = rows.find((el) => t >= Number(el.dataset.from) && t < Number(el.dataset.to))
    || rows.reduce((best, el) => (Math.abs(Number(el.dataset.from) - t)
      < Math.abs(Number(best.dataset.from) - t) ? el : best));
  row.scrollIntoView({ block: "start", behavior: reduceMotion() ? "auto" : "smooth" });
}

// --- orders ---------------------------------------------------------------
//
// The medication orders the blinded agent reads in Background and CurrentTherapy, by
// its rule (label_review_gui, 2026-10-16): PRESCRIPTIONS carries a date but no time, so
// an order is shown once its day is over. Grouped as the agent's tools group them.
// Validation only - the payload itself carries no orders.
function ordersPanel() {
  const o = S.data.orders;
  if (!o) return '<p class="ord-note">Medication orders are shown in the validation view.</p>';
  const rank = (g) => { const i = (o.group_order || []).indexOf(g); return i < 0 ? 999 : i; };
  const grouped = (list) => {
    const by = new Map();
    for (const e of list) { if (!by.has(e.group)) by.set(e.group, []); by.get(e.group).push(e); }
    return [...by.entries()].sort((a, b) => rank(a[0]) - rank(b[0]));
  };
  const section = (title, list, line) => `<h3 class="ord-h">${esc(title)}</h3>${list.length
    ? grouped(list).map(([g, rows]) => `<div class="ord-group"><span class="ord-g">${esc(g)}</span>
        <ul>${rows.map(line).join("")}</ul></div>`).join("")
    : '<p class="ord-note">None.</p>'}`;
  const running = section("Running orders", o.running, (e) => `<li><b>${esc(e.drug)}</b>${
    e.dose ? ` ${esc(e.dose)}` : ""}${e.route ? ` <span class="ord-r">${esc(e.route)}</span>` : ""}
    <span class="ord-d">dated ${clock(e.day_from)}–${clock(e.day_to)}</span></li>`);
  const record = section("Every order on record (from 24 h before ICU admission)", o.on_record,
    (e) => `<li><b>${esc(e.drug)}</b>${e.routes.length ? ` <span class="ord-r">${esc(e.routes.join("/"))}</span>` : ""}${
      e.orders > 1 ? ` <span class="ord-d">×${e.orders}</span>` : ""}</li>`);
  return `<div class="ord-wrap">${runningPanel()}<p class="ord-note">Orders carry a date but no time, so an order
    appears once its day is over - today's orders appear tomorrow. Times are hours:minutes after
    ICU admission.${o.vehicles ? ` ${o.vehicles} order line(s) naming only a container (bag,
    vial, syringe) are not shown.` : ""}</p>${running}${record}</div>`;
}

// What runs at the window edge, as the agent's CurrentTherapy and Procedures say it
// (label_review_gui.running_now, 2026-10-30): the vasopressor load in the agent's own
// sentence, then each infusion's rate and trend, then the lines and devices in place.
function runningPanel() {
  const n = S.data.running_now;
  if (!n) return "";
  const byId = new Map(S.data.records.map((r) => [r.id, r]));
  const line = (id) => {
    const r = byId.get(id);
    if (!r) return "";
    const x = r.extra || {};
    const rate = x.rate != null ? ` ${esc(fmtVal(x.rate))} ${esc(x.rate_unit || "")}` : "";
    const where = x.location ? ` <span class="ord-r">${esc(x.location)}</span>` : "";
    return `<li><b>${esc(shortName("", r))}</b>${rate}${where} <span class="ord-d">${runningBits(r).map(esc).join(" · ")}</span></li>`;
  };
  return `<h3 class="ord-h">Running now</h3>${n.vasopressor_load ? `<p class="ord-note"><b>${esc(n.vasopressor_load)}</b></p>` : ""}${
    n.infusions.length ? `<ul>${n.infusions.map(line).join("")}</ul>` : '<p class="ord-note">No infusion running.</p>'}
    <h3 class="ord-h">Lines and devices in place</h3>${
    n.in_place.length ? `<ul>${n.in_place.map(line).join("")}</ul>` : '<p class="ord-note">None recorded.</p>'}`;
}

// --- vitals ---------------------------------------------------------------
//
// The human eval GUI's monitor, carried over (2026-09-23):
// one dark tile per parameter - its label and unit in the parameter's colour, the
// last charted value large, median and range beneath, a trend under that. Colours
// are the bedside-monitor convention (Philips IntelliVue defaults): HR green, SpO2
// cyan, arterial pressure red, RR yellow, temperature white, CVP blue. Pressure is
// a capped bar from diastolic to systolic per reading, the mean as the line. This
// console's CSP drops style="" attributes, so text colour comes from a c-<key>
// class and the SVG takes its colours as attributes.
const MON_BG = "#111a24";
const MON = { hr: "#00e676", spo2: "#00e5ff", abp: "#ff5252", nbp: "#ff80ab", rr: "#ffea00",
              temp: "#eceff1", cvp: "#448aff", glu: "#ffab40", icp: "#e040fb", cpp: "#b388ff" };
const FLOW_GAP = 180;          // a longer silence breaks the line instead of bridging it
const NEAR_MIN = 75;           // how far the hover looks for a reading

// Intracranial pressure is filed with neurology (it leads that line in the timeline)
// but is read like a vital sign, so the overview draws it as one.
const isIcp = (r) => r.group === "neuro" && r.layout && r.layout.p === "icp"
  && ["ICP", "ICP 2", "CPP"].includes(r.layout.s);

function vitalTiles() {
  const vit = S.data.records.filter((r) => (r.group === "vital" || isIcp(r)) && r.t != null && r.layout);
  const claimed = new Set();
  const take = (test) => vit.filter((r) => {
    const hit = test(r.layout, r);
    if (hit) claimed.add(r.id);
    return hit;
  });
  const points = (rows, conv) => rows.map((r) => {
    const v = num(r.value);
    return v == null ? null : { t: r.t, v: conv ? conv(r, v) : v };
  }).filter(Boolean).sort((a, b) => a.t - b.t);
  const celsius = (r, v) => (/F/.test(r.unit || "") || v > 50 ? (v - 32) * 5 / 9 : v);
  const one = (s) => points(take((L) => L.s === s && !L.c));
  const pressure = (kind) => {
    const [sys, dia, mean] = ["s", "d", "m"].map((k) => points(take((L) => L.c === `${kind}.${k}`)));
    // Systolic and diastolic filed within five minutes are one reading.
    const band = sys.map((p) => {
      const d = dia.find((q) => Math.abs(q.t - p.t) <= 5);
      return d ? { t: p.t, hi: p.v, lo: d.v } : null;
    }).filter(Boolean);
    return { sys, dia, mean, band };
  };
  const tiles = [];
  const add = (tile) => {
    if (tile.lines.some((l) => l.length) || (tile.band || []).length) tiles.push(tile);
  };
  add({ key: "hr", label: "HR", unit: "bpm", lines: [one("HR")] });
  add({ key: "spo2", label: "SpO₂", unit: "%", yMax: 100, lines: [one("SpO2")] });
  for (const [kind, tag, what] of [["abp", "ART", "arterial line"], ["nbp", "NIBP", "non-invasive cuff"]]) {
    const bp = pressure(kind);
    add({ key: kind, label: "BP", tag, unit: "mmHg", bp, band: bp.band, lines: [bp.mean],
          note: `${what} · bars = systolic to diastolic, line = mean` });
  }
  add({ key: "rr", label: "RR", unit: "/min", lines: [one("RR")] });
  add({ key: "temp", label: "Temp", unit: "°C", digits: 1,
        lines: [points(take((L) => L.c === "temp.v"), celsius)] });
  add({ key: "cvp", label: "CVP", unit: "mmHg", lines: [one("CVP")] });
  add({ key: "glu", label: "Glucose", unit: "mg/dL", lines: [one("Glucose")] });
  add({ key: "icp", label: "ICP", unit: "mmHg", lines: [points(take((L) => L.s === "ICP" || L.s === "ICP 2"))] });
  add({ key: "cpp", label: "CPP", unit: "mmHg", lines: [one("CPP")] });
  take((L) => L.c === "temp.site");            // the site is a word, not a reading
  // Anything else charted as a vital sign: its last value, as text.
  const cut = S.data.window.end_min, others = new Map();
  for (const r of vit) {
    if (claimed.has(r.id) || r.t > cut) continue;
    others.set(r.name, r);                     // records are in time order: the last wins
  }
  return { tiles, others: [...others.values()] };
}

const lastBefore = (pts, cut) => {
  let hit = null;
  for (const p of pts) { if (p.t <= cut) hit = p; else break; }
  return hit;
};
const fmtNum = (v, digits) => (v == null ? "—" : digits ? v.toFixed(digits) : String(Math.round(v)));

function overviewRange(tiles) {
  const cut = S.data.window.end_min, which = overviewState().range;
  const ts = tiles.flatMap((t) => [...t.lines.flat(), ...(t.band || [])].map((p) => p.t));
  const first = ts.length ? Math.min(...ts) : cut - 60;
  const last = ts.length ? Math.max(...ts) : cut;
  if (which === "all") return [Math.min(first, cut - 60), S.validation ? cut : Math.max(last, cut)];
  // The monitor view stops at the edge in every mode: its minutes end there. Since 2026-12-15 it shows the last 150
  // minutes, the raw minutes the agent and the Oracle read (monitor_view.RAW_MINUTES), starting at the first
  // recorded minute when the recording begins later.
  if (which === "mon") return [Math.min(Math.max(cut - MON_SPAN, ts.length ? first : cut - MON_SPAN), cut - 30), cut];
  const span = which === "6" ? 360 : 1440;
  // Outside validation a quarter of the span past the edge, so the hindsight shows.
  return [cut - span, S.validation ? cut : cut + span / 4];
}

function tileHtml(tile, index, range) {
  const cut = S.data.window.end_min, d = tile.digits;
  let big = "—", when = null;
  if (tile.bp) {
    const [s, dia, m] = [tile.bp.sys, tile.bp.dia, tile.bp.mean].map((l) => lastBefore(l, cut));
    if (s && dia) big = `${fmtNum(s.v)}/${fmtNum(dia.v)}${m ? `<small>(${fmtNum(m.v)})</small>` : ""}`;
    else if (m || s) big = fmtNum((m || s).v);
    when = (s || m || dia || {}).t;
  } else {
    const p = lastBefore(tile.lines[0], cut);
    if (p) { big = fmtNum(p.v, d); when = p.t; }
  }
  // Median and range over what the chart shows, up to the decision time.
  const main = tile.bp ? (tile.bp.mean.length ? tile.bp.mean : tile.bp.sys) : tile.lines[0];
  const seen = main.filter((p) => p.t >= range[0] && p.t <= Math.min(range[1], cut)).map((p) => p.v);
  const sorted = seen.slice().sort((a, b) => a - b);
  const stats = seen.length > 1
    ? `${tile.bp ? "mean: " : ""}median ${fmtNum(sorted[Math.floor(sorted.length / 2)], d)} · ${
        fmtNum(sorted[0], d)}–${fmtNum(sorted[sorted.length - 1], d)} · ${seen.length} readings`
    : seen.length ? "1 reading in this range" : "no reading in this range before the decision time";
  const statsText = tile.readings
    ? `${stats.replace(/ · \d+ readings$/, "")} · ${tile.readings.filter((p) => p.t >= range[0] && p.t <= cut).length} cuff readings`
    : tile.dense ? stats.replace("readings", "minutes") : stats;
  // The monitor view: how long the value was outside the study's limits in the range shown, as the agent's text
  // counts it (a cuff pressure by reading, since the monitor holds a cuff value until the next one).
  const lim = tile.dense && MON_LIMITS[tile.key];
  let outside = "";
  const counted = tile.readings
    ? tile.readings.filter((p) => p.v != null && p.t >= range[0] && p.t <= Math.min(range[1], cut)).map((p) => p.v)
    : seen;
  if (lim && counted.length) {
    const r = counted.map((v) => Math.round(v));
    const below = lim.lo != null ? r.filter((v) => v < lim.lo).length : 0;
    const above = lim.hi != null ? r.filter((v) => v > lim.hi).length : 0;
    const what = lim.lo != null && lim.hi != null ? `outside ${lim.lo}–${lim.hi}`
      : lim.lo != null ? `below ${lim.lo}` : `above ${lim.hi}`;
    const unit = tile.key === "nbp" ? "readings" : "min";
    outside = `<div class="st st-out${below + above ? " is-out" : ""}">${esc(lim.name)} ${what}: ${
      below + above} of ${counted.length} ${unit}${lim.lo != null && lim.hi != null && below + above
      ? ` (${below} below, ${above} above)` : ""}</div>`;
  }
  return `<div class="tile c-${tile.key}">
    <div class="tt"><span class="pl">${esc(tile.label)}${tile.tag ? " " + esc(tile.tag) : ""}</span>
      <span class="pu">${esc(tile.unit)}</span>
      <span class="when">${when != null ? clock(when) : ""}</span></div>
    <div class="big">${big}</div>
    <div class="st">${statsText}</div>${outside}
    <div class="spark" data-spark="${index}"></div>
    ${tile.note ? `<div class="src">${esc(tile.note)}</div>` : ""}</div>`;
}

// The bedside monitor itself, one value per minute over the last six hours before the
// edge - the stream the agent reads (2026-09-29: the fourth view beside 6 h /
// 24 h / all). The server sends only minutes before the half hour's end.
const MON_SPAN = 150;

// The cuff measurements in a held NBP minute stream, as monitor_view.cuff_readings finds them: minutes where the
// rounded triple changes, changes within 2 minutes being one reading, timed at its first minute, read at its last.
function cuffReadings(sys, dia, mean) {
  const by = new Map();
  for (const [k, l] of [["s", sys], ["d", dia], ["m", mean]]) {
    for (const p of l) { const r = by.get(p.t) || {}; r[k] = Math.round(p.v); by.set(p.t, r); }
  }
  const ts = [...by.keys()].sort((a, b) => a - b), same = (a, b) => a.s === b.s && a.d === b.d && a.m === b.m;
  const idx = ts.filter((t, i) => i === 0 || !same(by.get(t), by.get(ts[i - 1])));
  const groups = [];
  for (const t of idx) {
    const g = groups[groups.length - 1];
    if (g && t - g[g.length - 1] <= 2) g.push(t); else groups.push([t]);
  }
  return groups.map((g) => ({ t: g[0], v: by.get(g[g.length - 1]).m }));
}
// The study's limits, as the agent's Vitals text counts them (monitor_view.LIMITS): minutes outside, values rounded.
const MON_LIMITS = { hr: { lo: 60, hi: 100, name: "HR" }, spo2: { lo: 94, name: "SpO₂" },
  abp: { lo: 65, name: "MAP" }, nbp: { lo: 65, name: "MAP" }, rr: { hi: 25, name: "RR" } };

function monitorTiles() {
  const ch = (S.data.monitor && S.data.monitor.channels) || {};
  const pts = (k) => (ch[k] || []).map(([t, v]) => ({ t, v }));
  const tiles = [];
  const add = (tile) => { if (tile.lines.some((l) => l.length) || (tile.band || []).length) tiles.push(tile); };
  const hr = pts("HR").length ? pts("HR") : pts("PULSE");
  add({ key: "hr", label: "HR", unit: "bpm", dense: true, lines: [hr] });
  add({ key: "spo2", label: "SpO₂", unit: "%", yMax: 100, dense: true, lines: [pts("SPO2")] });
  for (const [key, tag, s, d, m, what] of [["abp", "ART", "SBP", "DBP", "MAP", "arterial line"],
                                           ["nbp", "NIBP", "NBPS", "NBPD", "NBPM", "non-invasive cuff"]]) {
    const sys = pts(s), dia = pts(d), mean = pts(m);
    const readings = key === "nbp" ? cuffReadings(sys, dia, mean) : null;
    const lo = new Map(dia.map((p) => [p.t, p.v]));
    const band = sys.filter((p) => lo.has(p.t)).map((p) => ({ t: p.t, hi: p.v, lo: lo.get(p.t) }));
    add({ key, label: "BP", tag, unit: "mmHg", dense: true, bp: { sys, dia, mean }, band, lines: [mean], readings,
          note: `${what} · band = systolic to diastolic, line = mean` });
  }
  add({ key: "rr", label: "RR", unit: "/min", dense: true, lines: [pts("RESP")] });
  add({ key: "cvp", label: "CVP", unit: "mmHg", dense: true, lines: [pts("CVP")] });
  return tiles;
}

function monitorPanel() {
  const cut = S.data.window.end_min, ov = overviewState();
  const tiles = monitorTiles();
  if (!tiles.length) {
    return `<p class="ov-none">No bedside-monitor recording in the two and a half hours up to ${clock(cut)}.</p>`;
  }
  const range = overviewRange(tiles);
  ov.tiles = tiles; ov.vrange = range; ov.sparks = [];
  return `<div class="mon">
    <div class="mhd"><span>Bedside monitor · one value per minute · ${clock(range[0])} to ${clock(cut)}${
      range[0] > cut - MON_SPAN ? " (recording starts here)" : " · the last two and a half hours"}</span></div>
    <div class="tiles">${tiles.map((t, i) => tileHtml(t, i, range)).join("")}</div>
    <div class="note">The monitor's own numerics, one value per minute, up to the end of the half hour
      under assessment - the same stream the agent reads, over the same two and a half hours. The large number is
      the last minute before ${clock(cut)}; hover a trend for the value at that minute. The dashed line is the
      limit; below each value, how long it was outside it (heart rate 60–100/min, MAP at least 65 mmHg, SpO₂ at
      least 94 %, respiratory rate up to 25/min).</div></div>`;
}

function vitalPanel() {
  if (overviewState().range === "mon") return monitorPanel();
  const { tiles, others } = vitalTiles();
  const cut = S.data.window.end_min;
  if (!tiles.length && !others.length) {
    return `<p class="ov-none">No vital signs were charted ${S.validation
      ? "up to this point" : "in this stay"}.</p>`;
  }
  const range = overviewRange(tiles);
  const ov = overviewState();
  ov.tiles = tiles; ov.vrange = range; ov.sparks = [];
  const rest = others.map((r) => `<span>${esc(r.name)} <b>${esc(fmtVal(r.value))}${
    r.unit ? " " + esc(UNIT_TEXT[r.unit] ?? r.unit) : ""}</b> <i>${clock(r.t)}</i></span>`).join("");
  return `<div class="mon">
    <div class="mhd"><span>Vital signs ${S.validation ? `up to ${clock(cut)}`
        : `· whole stay · decision time ${clock(cut)}`}</span>
      <span class="lg"><span><i class="dot"></i>charted (nursing flowsheet)</span>${
        ov.focus != null ? `<span><i class="fc"></i>${clock(ov.focus)}, where you came from</span>` : ""}${
        S.validation ? "" : '<span><i class="hz"></i>after the decision time</span>'}</span></div>
    <div class="tiles">${tiles.map((t, i) => tileHtml(t, i, range)).join("")}</div>
    ${rest ? `<div class="others">${rest}</div>` : ""}
    <div class="note">Charted values from the nursing flowsheet, not the bedside monitor's
      minute-by-minute stream. The large number is the last charted before ${clock(cut)}; hover
      a trend for the readings at that time.</div></div>`;
}

function drawSparks() {
  const ov = overviewState();
  for (const el of $("ov-body").querySelectorAll(".spark[data-spark]")) {
    drawSpark(el, Number(el.dataset.spark), ov.tiles[Number(el.dataset.spark)], ov.vrange);
  }
}

function drawSpark(el, index, tile, range) {
  const W = Math.max(el.clientWidth, 200), H = 104, P = { l: 2, r: 36, t: 12, b: 15 };
  const [x0, x1] = range, cut = S.data.window.end_min, win = S.data.window;
  const c = MON[tile.key] || "#b0bec5";
  const inR = (p) => p.t >= x0 && p.t <= x1;
  const lines = tile.lines.map((l) => l.filter(inR));
  const band = (tile.band || []).filter(inR);
  const vals = [...lines.flat().map((p) => p.v), ...band.flatMap((b) => [b.hi, b.lo])];
  if (!vals.length) { el.innerHTML = '<div class="nodata">no readings in this range</div>'; return; }
  // A minute stream carries line flushes and probe artefacts (an arterial spike to 350):
  // scale the monitor view on the 1st-99th percentile and pin the rest to the edge.
  const sortedV = tile.dense ? vals.slice().sort((a, b) => a - b) : null;
  const q = (f) => sortedV[Math.min(sortedV.length - 1, Math.floor(f * sortedV.length))];
  const vmin = tile.dense ? q(0.01) : Math.min(...vals), vmax = tile.dense ? q(0.99) : Math.max(...vals);
  const pad = Math.max((vmax - vmin) * 0.18, tile.digits ? 0.3 : 2);
  let y0 = vmin - pad, y1 = vmax + pad;
  if (tile.yMax != null) y1 = Math.min(y1, tile.yMax + pad * 0.5);
  const X = (t) => P.l + (t - x0) / (x1 - x0) * (W - P.l - P.r);
  const Y = (v) => {
    const y = P.t + (1 - (v - y0) / (y1 - y0)) * (H - P.t - P.b);
    return tile.dense ? Math.min(H - P.b, Math.max(P.t, y)) : y;
  };
  const f = (n) => n.toFixed(1);
  let s = `<svg width="${W}" height="${H}" data-spark="${index}" role="img" aria-label="${
    esc(tile.label)} trend">`;
  if (!S.validation && cut < x1) {
    s += `<rect class="hind" x="${f(X(Math.max(cut, x0)))}" y="${P.t}" width="${
      f(X(x1) - X(Math.max(cut, x0)))}" height="${H - P.t - P.b}"/>`;
  }
  if (win.end_min > x0 && win.start_min < x1) {
    s += `<rect class="win" x="${f(X(Math.max(win.start_min, x0)))}" y="${P.t}" width="${
      f(Math.max(1.5, X(Math.min(win.end_min, x1)) - X(Math.max(win.start_min, x0))))}" height="${H - P.t - P.b}"/>`;
  }
  for (const v of [vmin, vmax]) {
    s += `<line class="gl" x1="${P.l}" x2="${W - P.r}" y1="${f(Y(v))}" y2="${f(Y(v))}"/>`
      + `<text x="${W - P.r + 5}" y="${f(Y(v) + 3)}">${fmtNum(v, tile.digits)}</text>`;
  }
  const lim = tile.dense && MON_LIMITS[tile.key];
  for (const v of lim ? [lim.lo, lim.hi].filter((x) => x != null && x > y0 && x < y1) : []) {
    // its number only where it does not sit on the range labels
    const free = [vmin, vmax].every((g) => Math.abs(Y(g) - Y(v)) > 10);
    s += `<line x1="${P.l}" x2="${W - P.r}" y1="${f(Y(v))}" y2="${f(Y(v))}" stroke="#ef9a9a" stroke-opacity=".7"
      stroke-width="1" stroke-dasharray="4 3"/>${free ? `<text x="${W - P.r + 5}" y="${f(Y(v) + 3)}" fill="#ef9a9a">${v}</text>` : ""}`;
  }
  const t0x = 0 > x0 && 0 < x1 ? X(0) : null;
  if (t0x != null) {
    s += `<line class="t0" x1="${f(t0x)}" x2="${f(t0x)}" y1="${P.t}" y2="${H - P.b}"/>`
      + `<text x="${f(t0x + 3)}" y="${H - 3}">ICU</text>`;
  }
  if (t0x == null || t0x - P.l > 40) s += `<text x="${P.l}" y="${H - 3}">${clock(x0)}</text>`;
  s += `<text x="${W - P.r}" y="${H - 3}" text-anchor="end">${S.validation ? "now" : clock(x1)}</text>`;
  if (!S.validation && cut > x0 && cut < x1) {
    s += `<line class="cut" x1="${f(X(cut))}" x2="${f(X(cut))}" y1="${P.t - 8}" y2="${H - P.b}"/>`
      + `<text class="cut-l" x="${f(X(cut) + 3)}" y="${P.t - 3}">decision ${clock(cut)}</text>`;
  }
  // The band breaks where the line breaks: a silence of hours is not a pressure.
  const runs = [];
  for (const p of band) {
    const run = runs[runs.length - 1];
    if (run && p.t - run[run.length - 1].t <= FLOW_GAP) run.push(p); else runs.push([p]);
  }
  for (const run of runs.filter((r) => r.length > 1)) {
    const top = run.map((p, k) => `${k ? "L" : "M"}${f(X(p.t))} ${f(Y(p.hi))}`).join(" ");
    const bot = run.slice().reverse().map((p) => `L${f(X(p.t))} ${f(Y(p.lo))}`).join(" ");
    s += `<path d="${top} ${bot} Z" fill="${c}" fill-opacity=".17" stroke="none"/>`;
  }
  // Each pressure reading as a bar from diastolic to systolic, capped at both
  // ends - how a pressure is charted on an anaesthesia record.
  const cap = band.length > 90 ? 2 : 3.5, bw = band.length > 90 ? 1.4 : 2;
  for (const p of tile.dense ? [] : band) {
    const x = X(p.t), yh = f(Y(p.hi)), yl = f(Y(p.lo));
    s += `<line x1="${f(x)}" x2="${f(x)}" y1="${yh}" y2="${yl}" stroke="${c}" stroke-width="${bw}" stroke-linecap="round"/>`
      + `<line x1="${f(x - cap)}" x2="${f(x + cap)}" y1="${yh}" y2="${yh}" stroke="${c}" stroke-width="${bw}" stroke-linecap="round"/>`
      + `<line x1="${f(x - cap)}" x2="${f(x + cap)}" y1="${yl}" y2="${yl}" stroke="${c}" stroke-width="${bw}" stroke-linecap="round"/>`;
  }
  for (const line of lines) {
    if (!line.length) continue;
    let d = "", prev = null;
    for (const p of line) {
      d += `${prev == null || p.t - prev > FLOW_GAP ? "M" : "L"}${f(X(p.t))} ${f(Y(p.v))} `;
      prev = p.t;
    }
    s += `<path d="${d}" fill="none" stroke="${c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    const r = line.length > 90 ? 2 : 3.5, rim = line.length > 90 ? 1 : 2;
    for (const p of tile.dense ? [] : line) {
      s += `<circle cx="${f(X(p.t))}" cy="${f(Y(p.v))}" r="${r}" fill="${c}" stroke="${MON_BG}" stroke-width="${rim}"/>`;
    }
  }
  const focus = overviewState().focus;
  if (focus != null && focus >= x0 && focus <= x1) {
    s += `<line class="focus" x1="${f(X(focus))}" x2="${f(X(focus))}" y1="${P.t}" y2="${H - P.b}"/>`;
  }
  s += `<line class="xh" x1="0" x2="0" y1="${P.t}" y2="${H - P.b}" visibility="hidden"/>`
    + `<rect x="0" y="0" width="${W}" height="${H}" fill="transparent"/></svg><div class="tip" hidden></div>`;
  el.innerHTML = s;
  overviewState().sparks[index] = { W, P, x0, x1, tile };
}

function overviewHover(e) {
  const svg = e.target.closest && e.target.closest(".spark svg");
  if (!svg) return;
  const meta = overviewState().sparks[Number(svg.dataset.spark)];
  if (!meta) return;
  const { W, P, x0, x1, tile } = meta;
  const mx = e.clientX - svg.getBoundingClientRect().left;
  const tip = svg.parentNode.querySelector(".tip"), xh = svg.querySelector(".xh");
  const hide = () => { xh.setAttribute("visibility", "hidden"); tip.hidden = true; };
  if (mx < P.l || mx > W - P.r) return hide();
  const t = x0 + (mx - P.l) / (W - P.l - P.r) * (x1 - x0);
  const near = (list) => {
    let best = null;
    for (const p of list) {
      const dd = Math.abs(p.t - t);
      if (p.t >= x0 && p.t <= x1 && dd <= NEAR_MIN && (!best || dd < best.d)) best = { p, d: dd };
    }
    return best && best.p;
  };
  const rows = [];
  if (tile.band) {
    const b = near(tile.band);
    if (b) rows.push(`sys/dia <b>${fmtNum(b.hi)}/${fmtNum(b.lo)}</b> <i>${clock(b.t)}</i>`);
  }
  for (const line of tile.lines) {
    const p = near(line);
    if (p) rows.push(`${tile.bp ? "mean" : "charted"} <b>${fmtNum(p.v, tile.digits)}</b> <i>${clock(p.t)}</i>`);
  }
  if (!rows.length) return hide();
  xh.setAttribute("x1", mx); xh.setAttribute("x2", mx); xh.setAttribute("visibility", "visible");
  tip.innerHTML = rows.join("<br>") + (!S.validation && t > S.data.window.end_min
    ? '<br><i>after the decision time</i>' : "");
  tip.hidden = false;
  tip.style.left = `${mx > W / 2 ? Math.max(0, mx - tip.offsetWidth - 10) : mx + 10}px`;
}

// --- record: the anaesthesia-record view --------------------------------------
//
// 2026-09-24, from two anaesthesia records (Narkoseprotokoll): one time
// axis; the vital signs as a chart (NIBP as the systolic V and diastolic A
// arrowheads, arterial pressure as a band, heart rate as dots); then a row per
// drug - a bolus is its dose written at the minute it was given, an infusion a
// line from start to stop with its rate where it changes, the total on the
// right; then the ventilation - a mode bar coloured by the kind of ventilation,
// spontaneous oxygen as a wavy line, and one row per ventilator parameter, the
// rows tinted by the mode running at the time.
const DRUG_CLASSES = [
  ["Vasoactive", /norepinephrine|levophed|epinephrine|vasopressin|phenylephrine|neosynephrine|dopamine|dobutamine|milrinone|isuprel|isoproterenol/i],
  ["Sedation and analgesia", /propofol|midazolam|versed|lorazepam|ativan|fentanyl|morphine|hydromorphone|dilaudid|dexmedetomidine|precedex|ketamine|diazepam|remifentanil/i],
  ["Neuromuscular blockade", /cisatracurium|nimbex|vecuronium|rocuronium|succinylcholine|pancuronium/i],
  ["Antiarrhythmic and rate control", /amiodarone|diltiazem|esmolol|metoprolol|labetalol|digoxin|adenosine|lidocaine|procainamide/i],
  ["Antimicrobial", /cillin|cef|penem|vancomycin|metronidazole|flagyl|floxacin|azithromycin|gentamicin|tobramycin|linezolid|daptomycin|fluconazole|micafungin|caspofungin|acyclovir|ganciclovir|bactrim|zosyn|clindamycin|doxycycline|colistin|aztreonam|tigecycline|voriconazole|ampho/i],
  ["Anticoagulation", /heparin|argatroban|bivalirudin|enoxaparin|lovenox|alteplase/i],
  ["Insulin", /insulin/i],
  ["Electrolytes", /potassium|\bkcl\b|magnesium|calcium|phos|bicarb/i],
  ["Blood products and colloid", /packed red|prbc|\bffp\b|fresh frozen|platelet|cryo|albumin/i],
  ["Fluids", /nacl|saline|\blr\b|lactated|dextrose|d5w|d10|sterile water|free water|solution|piggyback|plasma-?lyte|hespan/i],
  ["Nutrition and GI", /tube feed|tpn|ppn|nutren|replete|impact|promote|gastric meds|gt flush|famotidine|pepcid|pantoprazole|protonix|ranitidine/i],
];
const MODE_STYLE = {
  controlled: { label: "Controlled / assist", bar: "#2f5f9e", tint: "rgba(47,95,158,.10)" },
  simv: { label: "SIMV / MMV", bar: "#7b5cc4", tint: "rgba(123,92,196,.10)" },
  support: { label: "CPAP / pressure support", bar: "#2f8f5b", tint: "rgba(47,143,91,.10)" },
  aprv: { label: "APRV / bilevel", bar: "#b7791f", tint: "rgba(183,121,31,.11)" },
  niv: { label: "Non-invasive", bar: "#138a8a", tint: "rgba(19,138,138,.10)" },
  hfnc: { label: "High-flow nasal", bar: "#0e7490", tint: "rgba(14,116,144,.08)" },
  o2: { label: "Oxygen, spontaneous", bar: "#8a7a5c", tint: "rgba(138,122,92,.06)" },
  standby: { label: "Standby", bar: "#8a94a6", tint: "rgba(138,148,166,.09)" },
  other: { label: "Other", bar: "#64748b", tint: "rgba(100,116,139,.07)" },
};
// Ventilator rows, in the order a ventilator screen reads: settings, then measured.
const VENT_ROWS = [["FiO2", "FiO2", "%"], ["O2 flow", "O2 flow", "L/min"], ["PEEP", "PEEP", "cmH2O"],
  ["PS", "Pressure support", "cmH2O"], ["Vt set", "Vt set", "mL"], ["RR set", "RR set", "/min"],
  ["Ti", "Ti", "s"], ["I:E", "I:E", ""], ["Vt", "Vt measured", "mL"], ["Vt spont", "Vt spontaneous", "mL"],
  ["MV", "Minute volume", "L/min"], ["RR spont", "RR spontaneous", "/min"], ["Ppeak", "Ppeak", "cmH2O"],
  ["Pplat", "Pplat", "cmH2O"], ["Pmean", "Pmean", "cmH2O"], ["Cuff", "Cuff pressure", "cmH2O"]];

function modeFamily(mode) {
  const m = String(mode || "");
  if (/standby/i.test(m)) return "standby";
  if (/aprv|bi-?level|biphasic/i.test(m)) return "aprv";
  if (/simv|mmv/i.test(m)) return "simv";
  if (/cmv|assist|\bac\b|pcv|prvc|apv/i.test(m)) return "controlled";
  if (/cpap|psv|spont|sbt|pressure support/i.test(m)) return "support";
  return "other";
}
function deviceFamily(device) {
  const d = String(device || "");
  if (/endotracheal|tracheostomy tube/i.test(d)) return "invasive";
  if (/bipap|cpap mask|niv/i.test(d)) return "niv";
  if (/high flow nasal/i.test(d)) return "hfnc";
  if (/^none$/i.test(d.trim())) return "none";
  return "o2";
}

// The mode bar: what supported the breathing, from the charted ventilator mode
// and oxygen device. Each state runs until the next charting that changes it, and
// no further than four hours past the last airway charting before that.
function ventSegments(air) {
  // a mode or device charted without a value says nothing (it drew "null" on the strip)
  const events = air.filter((r) => ["Mode", "O2", "NIV mask"].includes(r.layout.s)
    && r.value != null && String(r.value).trim() !== "")
    .sort((a, b) => a.t - b.t);
  const flows = air.filter((r) => r.layout.s === "O2 flow").sort((a, b) => a.t - b.t);
  const times = air.map((r) => r.t).sort((a, b) => a - b);
  let mode = null, device = null;
  const states = [];
  for (const r of events) {
    if (r.layout.s === "Mode") mode = { v: String(r.value), t: r.t };
    else device = { v: String(r.value), t: r.t };
    const df = device ? deviceFamily(device.v) : null;
    let fam = null, label = null;
    if (df && df !== "invasive" && (!mode || device.t >= mode.t)) {
      if (df !== "none") { fam = df; label = device.v; }
    } else if (df === "niv") { fam = "niv"; label = device.v; }
    else if (mode) { fam = modeFamily(mode.v); label = mode.v; }
    else if (device) { fam = "other"; label = device.v; }
    const last = states[states.length - 1];
    if (last && last.fam === fam && last.label === label) continue;
    states.push({ t: r.t, fam, label });
  }
  return states.map((s, i) => {
    const next = i + 1 < states.length ? states[i + 1].t : Infinity;
    const before = times.filter((t) => t < next).pop();
    const end = Math.min(next, (before == null ? s.t : before) + 240);
    const flow = s.fam === "o2" || s.fam === "hfnc"
      ? flows.find((f) => f.t >= s.t - 5 && f.t < end) : null;
    return { ...s, end, flow };
  }).filter((s) => s.fam);
}

// Output, as a paper record's "Ausfuhr" (feedback on the Oracle check, 2026-11-17): a row per catheter, drain
// or tube as charted, urine first.
const OUTPUT_CLASSES = [
  ["Urine", /foley|void|condom|straight cath|suprapubic|nephrostomy|urostomy|ileal conduit|urine/i],
  ["Drains", /chest tube|pleural|mediastinal|pericardial|jackson pratt|\bjp\b|pigtail|drain|hemovac|blake|ventricular|lumbar|\bevd\b|wound vac|sump|biliary|t-tube|\btap\b|paracentesis|thoracentesis/i],
  ["Gastrointestinal", /gastric|emesis|stool|fecal|rectal|ostomy|residual|\bng\b|\bog\b/i],
  ["Blood loss", /\bebl\b|blood loss/i],
  ["Renal replacement", /ultrafiltrate|crrt|dialys|cvvh/i],
];
function outputRows() {
  const rows = new Map();
  for (const r of S.data.records.filter((x) => x.group === "output" && x.t != null && num(x.value) != null)) {
    const name = String(r.name || "").replace(/^OUT /, "");
    if (!rows.has(name)) {
      const cls = (OUTPUT_CLASSES.find(([, re]) => re.test(name)) || ["Other"])[0];
      rows.set(name, { name, cls, unit: r.unit || "mL", events: [] });
    }
    rows.get(name).events.push(r);
  }
  const order = [...OUTPUT_CLASSES.map(([c]) => c), "Other"];
  return [...rows.values()].sort((a, b) => order.indexOf(a.cls) - order.indexOf(b.cls)
    || a.name.localeCompare(b.name));
}

function drugRows() {
  const drugs = S.data.records.filter((r) => r.group === "drug" && r.t != null);
  const rows = new Map();
  for (const r of drugs) {
    const name = String(r.name || "").replace(/^IN /, "");
    if (!rows.has(name)) {
      const cls = (DRUG_CLASSES.find(([, re]) => re.test(name)) || ["Other"])[0];
      rows.set(name, { name, cls, events: [] });
    }
    rows.get(name).events.push(r);
  }
  const order = [...DRUG_CLASSES.map(([c]) => c), "Other"];
  return [...rows.values()].sort((a, b) => order.indexOf(a.cls) - order.indexOf(b.cls)
    || a.name.localeCompare(b.name));
}

// The Record is one time line over the whole stay (2026-10-05): it scrolls sideways, the
// names stay pinned on the left and the totals on the right, the time axis on top.
// In validation it ends at the edge of the half hour. How many hours fill the view
// is picked as on Vitals - the last 6, 12 or 24 h before the decision time, or the
// whole stay - instead of the -/+ zoom it had until 2026-11-02.
const REC_SPANS = ["6", "12", "24", "all"];
const REC_SPAN_DEFAULT = "12";
function recordRange(times) {
  const cut = S.data.window.end_min;
  const first = times.length ? Math.min(...times) : cut - 60;
  const last = times.length ? Math.max(...times) : cut;
  return [Math.min(first, cut - 60), S.validation ? cut : Math.max(last, cut)];
}

// Where the time line opens: the chosen hours up to the decision time, which sits
// at the right edge of the view - unless the reader came from a line older than
// that, which is then centred.
function placeRecord() {
  const ov = overviewState(), view = $("ov-body").querySelector(".rec-view");
  if (!view) return;
  const d = view.dataset, t0 = Number(d.t0), pxh = Number(d.pxh);
  const plot = Math.max(100, view.clientWidth - Number(d.l) - Number(d.r));
  const x = (t) => (t - t0) / 60 * pxh;
  const cut = S.data.window.end_min, shown = plot / pxh * 60;
  const at = ov.focus != null && ov.focus < cut - shown * 0.9 ? x(ov.focus) - plot / 2
    : x(cut) - plot + 12;
  view.scrollLeft = Math.max(0, at);
  // Opened from a medication or ventilation line: start at that section.
  const mark = ov.section && view.querySelector(`[data-rec-section="${ov.section}"]`);
  if (mark) {
    view.scrollTop = mark.getBoundingClientRect().top - view.getBoundingClientRect().top
      + view.scrollTop - 40;
  }
}

// The rhythm's colour on the Record tab: sinus calm, sinus fast or slow amber,
// atrial fibrillation and other tachyarrhythmias red, paced blue, blocks violet.
function rhythmKind(text) {
  const t = text.toLowerCase();
  if (/asystole|ventricular tach|vt |v fib|vf/.test(t)) return "rhy-arrest";
  if (/fibrillation|flutter|svt|supra ventricular/.test(t)) return "rhy-tachy";
  if (/paced/.test(t)) return "rhy-paced";
  if (/block|av |bbb|junctional/.test(t)) return "rhy-block";
  if (/tachycardia|bradycardia/.test(t)) return "rhy-sinusoff";
  return "rhy-sinus";
}

// The monitor's minutes for the Record (S.data.monitor_stay, monitor.stay on the
// server): compact per-minute arrays, never past the edge. span[k] is the first
// and last minute a channel has a value, so charted values fill in around it.
function monitorSeries() {
  const m = S.data.monitor_stay;
  if (!m || !m.channels || !m.channels.HR) return null;
  const n = Math.max(...Object.values(m.channels).map((v) => v.length));
  const span = {};
  for (const [k, v] of Object.entries(m.channels)) {
    const first = v.findIndex((x) => x != null);
    if (first < 0) continue;
    let last = v.length - 1;
    while (v[last] == null) last--;
    span[k] = [m.start + first, m.start + last];
  }
  return { start: m.start, n, ch: m.channels, span };
}

// A value per label slot: the median of the minutes since the last one, so the
// numeric row reads like the record's "num. Vitalparameter" at any zoom.
function monitorSamples(mon, key, pxh) {
  const v = mon.ch[key] || [], every = [5, 10, 15, 30, 60, 120].find((k) => k / 60 * pxh >= 30) || 120;
  const out = [];
  for (let i = 0; i < v.length; i += every) {
    const run = v.slice(i, i + every).filter((x) => x != null).sort((a, b) => a - b);
    if (run.length) out.push({ t: mon.start + i + every - 1, v: run[Math.floor(run.length / 2)] });
  }
  return out;
}

// Heart rate as a line, the arterial pressure as a band from diastolic to
// systolic with the mean on it, the cuff's readings as its ∨∧ marks - one
// bucket per pixel or so, a gap of more than five minutes breaks the line.
function drawMonitor(mon, { g, X, Y, f, inR, pxh, y0, y1 }) {
  const per = Math.max(1, Math.round(60 / pxh));
  const ch = (k) => mon.ch[k] || [];
  const buckets = (k, how) => {
    const v = ch(k), out = [];
    for (let i = 0; i < v.length; i += per) {
      const run = v.slice(i, i + per).filter((x) => x != null);
      out.push(run.length ? how(run) : null);
    }
    return out;
  };
  const mean = (r) => r.reduce((a, b) => a + b, 0) / r.length;
  const tAt = (i) => mon.start + i * per + (per - 1) / 2;
  const path = (vals) => {
    let d = "", gap = 99;
    vals.forEach((v, i) => {
      if (v == null || !inR(tAt(i))) { gap += per; return; }
      d += `${gap * 1 > 5 ? "M" : "L"}${f(X(tAt(i)))} ${f(Y(v))} `;
      gap = 0;
    });
    return d;
  };
  // arterial band
  const hi = buckets("SBP", (r) => Math.max(...r)), lo = buckets("DBP", (r) => Math.min(...r));
  let run = [];
  const flush = () => {
    if (run.length > 1) {
      const top = run.map((i) => `${f(X(tAt(i)))} ${f(Y(hi[i]))}`).join(" L");
      const bot = run.slice().reverse().map((i) => `${f(X(tAt(i)))} ${f(Y(lo[i]))}`).join(" L");
      g.push(`<path d="M${top} L${bot} Z" fill="${MON.abp}" fill-opacity=".16" stroke="${MON.abp}" stroke-opacity=".45" stroke-width=".8"/>`);
    }
    run = [];
  };
  hi.forEach((v, i) => (v != null && lo[i] != null && inR(tAt(i)) ? run.push(i) : flush()));
  flush();
  const map = path(buckets("MAP", mean));
  if (map) g.push(`<path d="${map}" fill="none" stroke="${MON.abp}" stroke-width="1.5"/>`);
  // the cuff: its readings at their minute
  const ns = ch("NBPS"), nd = ch("NBPD");
  ns.forEach((s, i) => {
    const t = mon.start + i;
    if (s == null || nd[i] == null || !inR(t)) return;
    const x = X(t), ys = Y(s), yd = Y(nd[i]);
    g.push(`<path d="M${f(x - 4)} ${f(ys - 5)} L${f(x)} ${f(ys)} L${f(x + 4)} ${f(ys - 5)} M${f(x - 4)} ${f(yd + 5)} L${f(x)} ${f(yd)} L${f(x + 4)} ${f(yd + 5)}" fill="none" stroke="#c2185b" stroke-width="1.8" stroke-linejoin="round"><title>${
      esc(`${clock(t)} · NIBP ${fmtNum(s)}/${fmtNum(nd[i])} (monitor)`)}</title></path>`);
  });
  // heart rate
  const hrPath = path(buckets("HR", mean));
  if (hrPath) g.push(`<path d="${hrPath}" fill="none" stroke="#1b9e4b" stroke-width="1.3"/>`);
  // hover: one strip per quarter hour with what the monitor showed then
  const sbp = ch("SBP"), dbp = ch("DBP"), mp = ch("MAP"), hr = ch("HR"), sp = ch("SPO2");
  const w = Math.max(2, 15 / 60 * pxh);
  for (let i = 0; i < mon.n; i += 15) {
    const t = mon.start + i;
    if (!inR(t)) continue;
    const pick = (v) => { for (let k = i; k < Math.min(i + 15, v.length); k++) if (v[k] != null) return v[k]; return null; };
    const parts = [pick(hr) != null ? `HR ${fmtNum(pick(hr))}` : "",
      pick(sbp) != null ? `ABP ${fmtNum(pick(sbp))}/${fmtNum(pick(dbp))} (${fmtNum(pick(mp))})` : "",
      pick(sp) != null ? `SpO₂ ${fmtNum(pick(sp))}` : ""].filter(Boolean);
    if (parts.length) {
      g.push(`<rect class="rec-hit" x="${f(X(t))}" y="${f(y0)}" width="${f(w)}" height="${f(y1 - y0)}"><title>${
        esc(`${clock(t)} · monitor · ${parts.join(" · ")}`)}</title></rect>`);
    }
  }
}

function recordPanel() {
  const { tiles } = vitalTiles();
  const air = S.data.records.filter((r) => r.group === "airway" && r.t != null && r.layout);
  const drugs = drugRows();
  const outRows = outputRows();
  // The minute monitor only where the reader is the blinded agent's peer (validation):
  // the monitor ends at the edge, so in a hindsight view the line changed its look at
  // the decision time. There the record is charted values throughout, as the Oracle
  // reads it (2026-11-02); the Vitals tab still offers "Monitor · 1 min".
  const mon = S.validation ? monitorSeries() : null;
  const times = [...tiles.flatMap((t) => t.lines.flat().map((p) => p.t)),
    ...air.map((r) => r.t), ...drugs.flatMap((d) => d.events.map((e) => e.t)),
    ...outRows.flatMap((o) => o.events.map((e) => e.t)),
    ...(mon ? [mon.start, mon.start + mon.n - 1] : [])];
  if (!times.length) return `<p class="ov-none">Nothing charted ${S.validation ? "up to this point" : "in this stay"}.</p>`;
  const [t0, t1] = recordRange(times);
  const body = $("ov-body");
  // the chosen hours fill the view; a shorter stay, or "All", fits into it
  const L = 212, R = 92, view = Math.max(760, (body.clientWidth || 1200) - 40);
  const span = overviewState().span, hours = (t1 - t0) / 60;
  const PW = (view - L - R) * Math.max(1, span === "all" ? 1 : hours / Number(span));
  const W = L + PW + R, pxh = PW / ((t1 - t0) / 60);
  const cut = S.data.window.end_min, win = S.data.window, focus = overviewState().focus;
  const X = (t) => L + (t - t0) / (t1 - t0) * PW;
  const inR = (t) => t >= t0 && t <= t1;
  const f = (n) => n.toFixed(1);
  const bg = [], g = [];            // row backgrounds underneath, marks on top
  let y = 0;
  const band = (h, fill) => bg.push(`<rect x="0" y="${y}" width="${W}" height="${h}" fill="${fill}"/>`);
  const section = (key, title, fill, note) => {
    band(24, fill);
    g.push(`<text class="rec-sec" x="10" y="${y + 16}">${esc(title)}</text>`
      + (note ? `<text class="rec-secnote" x="${L + 6}" y="${y + 16}">${note}</text>` : "")
      + `<rect data-rec-section="${key}" x="0" y="${y}" width="1" height="1" fill="none"/>`);
    y += 24;
  };
  // A short row keeps its unit on the name's line; a drug row has room for two.
  const rowLabel = (text, sub, h) => g.push(h < 26
    ? `<text class="rec-lab" x="10" y="${y + h / 2 + 4}">${esc(text)}${sub
        ? `<tspan class="rec-sub" dx="5">${esc(sub)}</tspan>` : ""}</text>`
    : `<text class="rec-lab" x="10" y="${y + h / 2 + (sub ? -1 : 4)}">${esc(text)}</text>${
        sub ? `<text class="rec-sub" x="10" y="${y + h / 2 + 11}">${esc(sub)}</text>` : ""}`);
  // Numbers at their minute, thinned so they never overprint: a value is written
  // when it changes and there is room, or when the last written one is far back -
  // or wherever there is room, for volumes (every one counts, not only a change).
  const numbers = (pts, fmt, h, cls, every = false) => {
    let lastX = -1e9, lastV = null, prev = null;
    for (const p of pts) {
      if (!inR(p.t)) continue;
      const x = X(p.t), text = fmt(p);
      const changed = prev !== null && text !== prev;
      g.push(`<line class="rec-tick" x1="${f(x)}" x2="${f(x)}" y1="${y + h - 7}" y2="${y + h - 2}"><title>${
        esc(`${clock(p.t)} · ${text}`)}</title></line>`);
      const room = x - lastX >= Math.max(24, text.length * 6.6 + 6);
      if (room && (every || text !== lastV || x - lastX >= 120)) {
        g.push(`<text class="rec-num${changed ? " chg" : ""}${cls ? " " + cls : ""}" x="${f(x + 2)}" y="${y + h - 8}">${esc(text)}<title>${
          esc(`${clock(p.t)} · ${text}`)}</title></text>`);
        lastX = x; lastV = text;
      }
      prev = text;
    }
  };

  // 1 - vital signs, as a chart on one 0-200 scale, as on a paper record
  const hr = (tiles.find((t) => t.key === "hr") || { lines: [[]] }).lines[0];
  const abp = tiles.find((t) => t.key === "abp"), nbp = tiles.find((t) => t.key === "nbp");
  section("vitals", "Vital signs", "#fbe9ea");
  const CH = 170, top = y + 8, bottom = y + CH - 14;
  const allBp = [...(abp ? abp.band.flatMap((b) => [b.hi, b.lo]) : []), ...(nbp ? nbp.band.flatMap((b) => [b.hi, b.lo]) : []),
    ...hr.map((p) => p.v)];
  const vmax = Math.max(200, ...allBp.filter((v) => v < 320)) + 5;
  const Y = (v) => bottom - (Math.min(v, vmax) / vmax) * (bottom - top);
  for (let v = 0; v <= vmax; v += 40) {
    g.push(`<line class="rec-grid" x1="${L}" x2="${L + PW}" y1="${f(Y(v))}" y2="${f(Y(v))}"/>`
      + `<text class="rec-axisnum" x="${L - 6}" y="${f(Y(v) + 3)}">${v}</text>`);
  }
  g.push(`<text class="rec-lab" x="10" y="${y + 22}"><tspan class="k-hr">●</tspan> HR</text>`
    + `<text class="rec-lab" x="10" y="${y + 40}"><tspan class="k-abp">▮</tspan> ABP</text>`
    + `<text class="rec-lab" x="10" y="${y + 58}"><tspan class="k-nbp">∨∧</tspan> NIBP</text>`
    + `<text class="rec-sub" x="10" y="${y + 76}">mmHg and beats/min</text>`
    + (mon ? `<text class="rec-sub" x="10" y="${y + 92}">bedside monitor, 1/min</text>` : ""));
  // The monitor where it ran (2026-10-05: HR and pressure from the monitor,
  // as on an anaesthesia record); a charted value only where it has nothing.
  const monHas = (k) => mon && mon.span[k];
  const offMon = (k) => (t) => !monHas(k) || t < mon.span[k][0] || t > mon.span[k][1];
  if (mon) drawMonitor(mon, { g, X, Y, f, inR, pxh, y0: top, y1: bottom });
  if (abp) {
    const run = abp.band.filter((b) => inR(b.t) && offMon("SBP")(b.t));
    for (const b of run) {
      g.push(`<line x1="${f(X(b.t))}" x2="${f(X(b.t))}" y1="${f(Y(b.hi))}" y2="${f(Y(b.lo))}" stroke="${MON.abp}" stroke-opacity=".35" stroke-width="4"><title>${
        esc(`${clock(b.t)} · ABP ${fmtNum(b.hi)}/${fmtNum(b.lo)}`)}</title></line>`);
    }
    const mean = abp.bp.mean.filter((p) => inR(p.t) && offMon("MAP")(p.t));
    if (mean.length) {
      let d = "", prev = null;
      for (const p of mean) { d += `${prev == null || p.t - prev > FLOW_GAP ? "M" : "L"}${f(X(p.t))} ${f(Y(p.v))} `; prev = p.t; }
      g.push(`<path d="${d}" fill="none" stroke="${MON.abp}" stroke-width="1.6"/>`);
    }
  }
  if (nbp) {
    for (const b of nbp.band.filter((p) => inR(p.t) && offMon("NBPS")(p.t))) {
      const x = X(b.t), ys = Y(b.hi), yd = Y(b.lo);
      g.push(`<path d="M${f(x - 4)} ${f(ys - 5)} L${f(x)} ${f(ys)} L${f(x + 4)} ${f(ys - 5)} M${f(x - 4)} ${f(yd + 5)} L${f(x)} ${f(yd)} L${f(x + 4)} ${f(yd + 5)}" fill="none" stroke="#c2185b" stroke-width="1.8" stroke-linejoin="round"><title>${
        esc(`${clock(b.t)} · NIBP ${fmtNum(b.hi)}/${fmtNum(b.lo)}`)}</title></path>`);
    }
  }
  for (const p of hr.filter((q) => inR(q.t) && offMon("HR")(q.t))) {
    g.push(`<circle cx="${f(X(p.t))}" cy="${f(Y(p.v))}" r="2.6" fill="#1b9e4b"><title>${esc(`${clock(p.t)} · HR ${fmtNum(p.v)}`)}</title></circle>`);
  }
  y += CH;
  // numeric vitals, as the record's "num. Vitalparameter" rows
  for (const [key, label, unit, digits] of [["spo2", "SpO₂", "%"], ["rr", "Respiratory rate", "/min"],
    ["temp", "Temperature", "°C", 1], ["cvp", "CVP", "mmHg"], ["icp", "ICP", "mmHg"],
    ["cpp", "CPP", "mmHg"], ["glu", "Glucose", "mg/dL"]]) {
    const tile = tiles.find((t) => t.key === key);
    let pts = tile ? tile.lines[0] : [];
    if (key === "spo2" && monHas("SPO2")) {
      pts = [...monitorSamples(mon, "SPO2", pxh), ...pts.filter((p) => offMon("SPO2")(p.t))]
        .sort((a, b) => a.t - b.t);
    }
    if (!pts.some((p) => inR(p.t))) continue;
    band(22, key === "icp" || key === "cpp" ? "#f7effb" : "#fdf5f5");
    rowLabel(label, key === "spo2" && monHas("SPO2") ? `${unit} · monitor` : unit, 22);
    numbers(pts, (p) => fmtNum(p.v, digits), 22);
    y += 22;
  }
  // The monitor's rhythm as charted: each entry holds until the next (at most 8 h),
  // coloured by kind, with its abbreviation where it changes.
  const rhythm = S.data.records.filter((r) => r.name === "Heart rhythm" && r.t != null
    && r.value != null).sort((a, b) => a.t - b.t);
  if (rhythm.some((r) => r.t <= t1)) {
    band(24, "#fdf5f5");
    rowLabel("Rhythm", "as charted", 24);
    const mid = y + 12, names = [];      // names after every segment, or the next covers them
    let lastLabelX = -1e9, lastShort = null;
    rhythm.forEach((r, i) => {
      const next = rhythm[i + 1];
      const end = Math.min(next ? next.t : r.t + 480, r.t + 480, S.validation ? cut : t1);
      if (end < t0 || r.t > t1) return;
      const text = String(r.value), short = text.split(" (")[0];
      const x0 = X(Math.max(r.t, t0)), x1 = X(Math.min(end, t1));
      g.push(`<rect class="rec-rhy ${rhythmKind(text)}" x="${f(x0)}" y="${mid - 7}" width="${
        f(Math.max(2, x1 - x0))}" height="14" rx="2"><title>${esc(`${clock(r.t)} · ${text}`)}</title></rect>`);
      if (short !== lastShort && x0 - lastLabelX >= short.length * 6.6 + 8) {
        names.push(`<text class="rec-rhy-t" x="${f(x0 + 3)}" y="${mid + 4}">${esc(short)}<title>${
          esc(`${clock(r.t)} · ${text}`)}</title></text>`);
        lastLabelX = x0;
      }
      lastShort = short;
    });
    g.push(...names);
    y += 24;
  }

  // 2 - output, under the vital signs where it is read with them (urine output belongs to the renal
  // picture): a row per catheter, drain or tube, each volume at its charting time, the total over
  // the whole time line on the right
  const shownOut = outRows.filter((o) => o.events.some((e) => inR(e.t)));
  section("output", "Output", "#f5e9cf", shownOut.length ? "" : "none charted");
  let outCls = null;
  for (const o of shownOut) {
    if (o.cls !== outCls) {
      outCls = o.cls;
      band(18, "#fbf4e4");
      g.push(`<text class="rec-cls" x="10" y="${y + 13}">${esc(outCls)}</text>`);
      y += 18;
    }
    const h = 24;
    band(h, "#fffbf3");
    rowLabel(o.name, o.unit, h);
    const pts = o.events.map((e) => ({ t: e.t, v: num(e.value) })).sort((a, b) => a.t - b.t);
    numbers(pts, (p) => fmtNum(p.v), h, "", true);
    const sum = `${fmtNum(pts.filter((p) => inR(p.t)).reduce((s, p) => s + p.v, 0))} ${o.unit}`;
    g.push(`<rect class="rec-total" x="${L + PW + 8}" y="${y + 4}" width="${R - 12}" height="${h - 8}" rx="8"/>`
      + `<text class="rec-totaltext" x="${L + PW + 8 + (R - 12) / 2}" y="${y + h / 2 + 4}">${esc(sum)}<title>${
        esc(`total over the whole time line: ${sum}`)}</title></text>`);
    y += h;
  }

  // 3 - medication, a row per drug, grouped the way a physician sorts them
  const shownDrugs = drugs.filter((d) => d.events.some((e) => inR(e.t)
    || (e.extra && e.extra.end != null && e.t < t1 && e.extra.end > t0)));
  section("meds", "Medication", "#dcefdc", shownDrugs.length ? "" : "none given");
  let cls = null;
  for (const d of shownDrugs) {
    if (d.cls !== cls) {
      cls = d.cls;
      band(18, "#eef7ee");
      g.push(`<text class="rec-cls" x="10" y="${y + 13}">${esc(cls)}</text>`);
      y += 18;
    }
    const h = 28;
    band(h, "#f6fbf6");
    const rates = [...new Set(d.events.filter((e) => e.extra && e.extra.rate != null).map((e) => e.extra.rate_unit || ""))];
    const doses = [...new Set(d.events.filter((e) => !(e.extra && e.extra.rate != null)).map((e) => e.unit || ""))];
    rowLabel(d.name, [rates.length ? `rate ${rates.join(", ")}` : "", doses.filter(Boolean).length
      ? `dose ${doses.filter(Boolean).join(", ")}` : ""].filter(Boolean).join(" · "), h);
    let lastRate = null, lastEnd = null, lastLabelX = -1e9;
    const total = new Map();
    for (const e of d.events.slice().sort((a, b) => a.t - b.t)) {
      const x = e.extra || {}, end = x.end != null ? x.end : e.t;
      if (end < t0 || e.t > t1) continue;
      if (inR(e.t) && num(e.value) != null) total.set(e.unit || "", (total.get(e.unit || "") || 0) + num(e.value));
      const x0 = X(Math.max(e.t, t0)), x1 = X(Math.min(end, t1)), mid = y + h / 2 + 3;
      const what = `${clock(e.t)}${x.running ? "" : end > e.t + 1 ? `–${clock(end)}` : ""}${
        e.value == null ? "" : ` · ${fmtVal(e.value)} ${e.unit || ""}`}${
        x.rate != null ? ` at ${fmtVal(x.rate)} ${x.rate_unit || ""}` : ""}${x.status ? ` · ${String(x.status).toLowerCase()}` : ""}${
        x.running ? ` · ${runningBits(e).join(" · ")}` : ""}`;
      if (x.rate != null || end - e.t > 15) {
        // an infusion (or a dose run in over more than 15 minutes): a line
        const fluid = /Fluids|Blood/.test(d.cls);
        g.push(`<line x1="${f(x0)}" x2="${f(Math.max(x1, x0 + 1.5))}" y1="${mid}" y2="${mid}" class="rec-inf${fluid ? " fluid" : ""}"><title>${esc(what)}</title></line>`);
        const label = x.rate != null ? fmtVal(x.rate) : e.value == null ? (x.as_started || "running") : `${fmtVal(e.value)}`;
        const starts = x.rate == null || lastRate !== x.rate || lastEnd == null || e.t - lastEnd > 5;
        if (starts && inR(e.t)) {
          g.push(`<line x1="${f(x0)}" x2="${f(x0)}" y1="${mid - 5}" y2="${mid + 5}" class="rec-mark"/>`);
          if (x0 - lastLabelX >= label.length * 6.6 + 6) {
            g.push(`<text class="rec-num" x="${f(x0 + 2)}" y="${mid - 5}">${esc(label)}<title>${esc(what)}</title></text>`);
            lastLabelX = x0;
          }
        }
        lastRate = x.rate; lastEnd = end;
      } else if (inR(e.t)) {
        // a bolus: the dose at the minute, as on the paper record
        g.push(`<line x1="${f(x0)}" x2="${f(x0)}" y1="${mid - 3}" y2="${mid + 5}" class="rec-mark bolus"><title>${esc(what)}</title></line>`);
        const label = fmtVal(e.value);
        if (x0 - lastLabelX >= label.length * 6.6 + 6) {
          g.push(`<text class="rec-num bolus" x="${f(x0 + 2)}" y="${mid - 3}">${esc(label)}<title>${esc(what)}</title></text>`);
          lastLabelX = x0;
        }
      }
    }
    const sum = [...total.entries()].map(([u, v]) => `${fmtNum(v, v < 10 && v % 1 ? 2 : 0)} ${u}`.trim()).join(" + ");
    if (sum) {
      g.push(`<rect class="rec-total" x="${L + PW + 8}" y="${y + 4}" width="${R - 12}" height="${h - 8}" rx="8"/>`
        + `<text class="rec-totaltext" x="${L + PW + 8 + (R - 12) / 2}" y="${y + h / 2 + 4}">${esc(sum.length > 13 ? sum.slice(0, 12) + "…" : sum)}<title>${
          esc(`total in this view: ${sum}`)}</title></text>`);
    }
    y += h;
  }

  // 4 - ventilation: the mode bar, then one row per parameter
  const segs = ventSegments(air);
  const ventTop = y;
  section("vent", "Ventilation", "#e6dcf2",
    Object.entries(MODE_STYLE).filter(([k]) => segs.some((s) => s.fam === k))
      .map(([, st]) => `<tspan fill="${st.bar}">■</tspan> ${esc(st.label)}`).join("   "));
  const MH = 28;
  band(MH, "#f7f3fb");
  rowLabel("Mode / oxygen", "as charted", MH);
  for (const s of segs) {
    if (s.end < t0 || s.t > t1) continue;
    const st = MODE_STYLE[s.fam] || MODE_STYLE.other;
    const a = X(Math.max(s.t, t0)), b = X(Math.min(s.end, t1)), mid = y + MH / 2 + 2;
    const text = `${s.label}${s.flow ? ` · ${fmtVal(s.flow.value)} L/min` : ""}`;
    const tip = `${clock(s.t)}–${clock(s.end)} · ${text}`;
    if (s.fam === "o2" || s.fam === "hfnc") {
      // spontaneous breathing with oxygen: the paper record's wavy line
      let d = `M${f(a)} ${mid}`;
      for (let x = a; x < b; x += 8) d += ` q2 -4 4 0 q2 4 4 0`;
      g.push(`<path d="${d}" fill="none" stroke="${st.bar}" stroke-width="1.3"><title>${esc(tip)}</title></path>`);
    } else {
      g.push(`<rect x="${f(a)}" y="${mid - 5}" width="${f(Math.max(1.5, b - a))}" height="10" rx="2" fill="${st.bar}"><title>${esc(tip)}</title></rect>`);
    }
    g.push(`<line x1="${f(a)}" x2="${f(a)}" y1="${y + 3}" y2="${y + MH - 3}" stroke="${st.bar}" stroke-width="1.5"/>`);
    if (b - a > text.length * 6.2 + 8) {
      g.push(`<text class="rec-mode" x="${f(a + 4)}" y="${y + 9}">${esc(text)}</text>`);
    }
  }
  y += MH;
  const paramTop = y;
  const byShort = (s) => air.filter((r) => r.layout.s === s).sort((a, b) => a.t - b.t);
  for (const [s, label, unit] of VENT_ROWS) {
    let pts;
    if (s === "I:E") {
      const parts = air.filter((r) => r.layout.c === "ie.i" || r.layout.c === "ie.e");
      const byMin = new Map();
      for (const r of parts) {
        const k = Math.round(r.t);
        if (!byMin.has(k)) byMin.set(k, { t: r.t });
        byMin.get(k)[r.layout.c] = fmtVal(r.value);
      }
      pts = [...byMin.values()].filter((p) => p["ie.i"] && p["ie.e"]).sort((a, b) => a.t - b.t)
        .map((p) => ({ t: p.t, text: `${p["ie.i"]}:${p["ie.e"]}` }));
    } else {
      pts = byShort(s).filter((r) => r.value != null && r.value !== "").map((r) => ({ t: r.t, text: fmtVal(r.value) }));
    }
    if (!pts.some((p) => inR(p.t))) continue;
    band(22, "#fbf9fd");
    rowLabel(label, unit, 22);
    numbers(pts, (p) => p.text, 22);
    y += 22;
  }
  const weaning = air.filter((r) => r.layout.p === "weaning" && inR(r.t));
  if (weaning.length) {
    band(24, "#fbf9fd");
    rowLabel("Weaning", "trials and deferrals", 24);
    let lastX = -1e9;
    for (const r of weaning.sort((a, b) => a.t - b.t)) {
      const x = X(r.t), text = r.layout.s || r.name;
      g.push(`<path d="M${f(x)} ${y + 6} l4 7 l-8 0 z" fill="#7b5cc4"><title>${esc(`${clock(r.t)} · ${r.name}${r.value != null ? ": " + r.value : ""}`)}</title></path>`);
      if (x - lastX > text.length * 6 + 10) { g.push(`<text class="rec-mode" x="${f(x + 6)}" y="${y + 20}">${esc(text)}</text>`); lastX = x; }
    }
    y += 24;
  }
  // the mode running at the time, tinted behind the parameter rows
  const tints = segs.filter((s) => !(s.end < t0 || s.t > t1)).map((s) =>
    `<rect x="${f(X(Math.max(s.t, t0)))}" y="${paramTop}" width="${f(Math.max(0, X(Math.min(s.end, t1)) - X(Math.max(s.t, t0))))}" height="${y - paramTop}" fill="${(MODE_STYLE[s.fam] || MODE_STYLE.other).tint}"/>`);
  const H = y + 6;

  // over everything: hour grid, the half hour under assessment, the decision
  // time, hindsight, and where the reader came from
  const step = [15, 30, 60, 120, 180, 360, 720, 1440].find((m) => m / 60 * pxh >= 64) || 1440;
  const grid = [], axis = [];
  for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) {
    grid.push(`<line class="rec-vgrid" x1="${f(X(t))}" x2="${f(X(t))}" y1="0" y2="${H}"/>`);
    axis.push(`<line class="rec-vgrid" x1="${f(X(t))}" x2="${f(X(t))}" y1="18" y2="28"/><text class="rec-axis" x="${f(X(t))}" y="14">${clock(t)}</text>`);
  }
  // under the axis labels: the half hour. (The timeline's stretch on screen was
  // marked here too until 2026-11-09 - an
  // unexplained grey beside the half hour, of no use for the judgement. The strip
  // rail and the Labs columns still show it.)
  const over = [], under = [];
  if (win.end_min > t0 && win.start_min < t1) {
    const wx = f(X(Math.max(win.start_min, t0))), ww = f(Math.max(2, X(Math.min(win.end_min, t1)) - X(Math.max(win.start_min, t0))));
    over.push(`<rect class="rec-win" x="${wx}" y="0" width="${ww}" height="${H}"/>`);
    under.push(`<rect class="rec-axwin" x="${wx}" y="0" width="${ww}" height="30"/>`);
  }
  if (!S.validation && cut < t1) {
    over.push(`<rect class="rec-hind" x="${f(X(Math.max(cut, t0)))}" y="0" width="${f(X(t1) - X(Math.max(cut, t0)))}" height="${H}"/>`);
  }
  if (cut >= t0 && cut <= t1) {
    over.push(`<line class="rec-cut" x1="${f(X(cut))}" x2="${f(X(cut))}" y1="0" y2="${H}"/>`);
    axis.push(`<text class="rec-axis cut" x="${f(X(cut))}" y="26">${S.validation ? "now" : "decision"}</text>`);
  }
  // the reader came from a record: its time, unless it lies in the half hour, which is
  // already marked (from the half hour's own Charts button the focus is the decision
  // time, and a solid line hid the dashed one)
  if (focus != null && inR(focus) && !(focus >= win.start_min && focus <= win.end_min)) {
    over.push(`<line class="rec-focus" x1="${f(X(focus))}" x2="${f(X(focus))}" y1="0" y2="${H}"/>`);
  }
  // One drawing, shown through three windows of a grid that scrolls both ways:
  // names pinned left, the time line in the middle, totals pinned right, the
  // axis pinned on top (CSS: .rec-view). SVG viewBoxes do the cropping, so no
  // inline style is needed (the console's CSP drops it).
  const content = `${bg.join("")}${tints.join("")}${grid.join("")}${g.join("")}${over.join("")}
      <line class="rec-edge" x1="${L}" x2="${L}" y1="0" y2="${H}"/><line class="rec-edge" x1="${L + PW}" x2="${L + PW}" y1="0" y2="${H}"/>`;
  const part = (cls, x, w, h, inner, label) => `<svg class="${cls}" width="${f(w)}" height="${h}"
      viewBox="${f(x)} 0 ${f(w)} ${h}"${label ? ` role="img" aria-label="${label}"` : ' aria-hidden="true"'}>${inner}</svg>`;
  return `<div class="rec">
    <div class="rec-view" data-t0="${t0}" data-pxh="${pxh}" data-l="${L}" data-r="${R}">
      <div class="rec-canvas">
        <div class="rec-corner"></div>
        ${part("rec-axisbar", L, PW, 30, under.join("") + axis.join(""))}
        <div class="rec-corner right"><span>total</span></div>
        ${part("rec-names", 0, L, H, content)}
        ${part("rec-body", L, PW, H, content, "Vital signs, medication, output and ventilation on one time axis")}
        ${part("rec-totals", L + PW, R, H, content)}
      </div>
    </div>
    <p class="ov-foot">${mon ? "Heart rate, blood pressure and SpO₂ from the bedside monitor, one value per minute, "
        + "up to the decision time; elsewhere charted values, the nursing flowsheet. " : "Charted values, the nursing flowsheet. "}A bolus
      is its dose at the minute it was given; an infusion is a line with its rate where the rate
      changes; output is each volume at the time it was charted. The total is what was given, or came
      out, over the whole time line. Scroll sideways along the stay;
      the buttons above set how many hours fill the view. Hover any mark for its exact time and value.
      The blue band is the half hour under assessment.${S.validation ? "" : " Faded: after the decision time."}</p></div>`;
}

// --- labs -------------------------------------------------------------------

// A blood gas's oxygen rows, read against the arterial range only on an arterial sample.
const VENOUS_O2 = /^(pO2|Oxygen Saturation)\b/i;
function labTable() {
  const labs = S.data.records.filter((r) => r.group === "lab" && r.t != null);
  if (!labs.length) {
    return `<p class="ov-none">No laboratory results ${S.validation
      ? "up to this point" : "in this stay"}.</p>`;
  }
  const cut = S.data.window.end_min, win = S.data.window;
  const times = [...new Set(labs.map((r) => Math.round(r.t)))].sort((a, b) => a - b);
  const col = new Map(times.map((t, i) => [t, i]));
  const table = (S.data.groups.lab || {}).panels || [];
  const rows = new Map();
  for (const r of labs) {
    if (!rows.has(r.name)) {
      const L = r.layout || { pr: table.length - 1, r: 999 };
      rows.set(r.name, { name: shortName("lab", r), full: r.name, unit: r.unit, pr: L.pr, rank: L.r,
                         ref: null, cells: [] });
    }
    const row = rows.get(r.name);
    const x = r.extra || {};
    if (x.ref && x.ref[0] !== x.ref[1]) row.ref = x.ref;
    row.cells[col.get(Math.round(r.t))] = r;          // a repeat at the same minute: the later one
  }
  const ordered = [...rows.values()].sort((a, b) => a.pr - b.pr || a.rank - b.rank
    || a.name.localeCompare(b.name));
  const lastKnown = times.filter((t) => t <= cut).pop();
  const focus = overviewState().focus;
  const focusT = focus == null ? null : Math.round(focus);
  const head = times.map((t) => {
    const cls = [t > cut && !S.validation ? "hind" : "", t >= win.start_min && t <= win.end_min ? "now" : "",
                 t === lastKnown ? "at-edge" : "", t === focusT ? "focus" : ""].filter(Boolean).join(" ");
    return `<th class="t ${cls}" data-t="${t}">${clock(t)}</th>`;
  }).join("");
  const body = [];
  let panel = null;
  for (const row of ordered) {
    if (row.pr !== panel) {
      panel = row.pr;
      body.push(`<tr class="lab-panel"><th colspan="2">${esc((table[panel] || {}).label || "Other labs")}</th>
        <td colspan="${times.length}"></td></tr>`);
    }
    const cells = times.map((t, i) => {
      const r = row.cells[i];
      const hind = (t > cut && !S.validation ? " hind" : "") + (t === lastKnown ? " at-edge" : "")
        + (t === focusT ? " focus" : "");
      if (!r) return `<td class="c${hind}"></td>`;
      const v = num(r.value), x = r.extra || {};
      // A venous sample's oxygen is not measured against the arterial range (icu_gold.lab_display:
      // extra.specimen); the specimen row itself is set off where it is not arterial.
      const venousO2 = !!x.specimen && x.specimen !== "arterial" && VENOUS_O2.test(row.full);
      const dir = venousO2 ? "" : v != null && row.ref ? (v < num(row.ref[0]) ? "lo" : v > num(row.ref[1]) ? "hi" : "")
        : (x.flag ? "ab" : "");
      const glyph = dir === "hi" ? " ↑" : dir === "lo" ? " ↓" : dir === "ab" ? " *" : "";
      const spec = r.layout && r.layout.c === "lead" ? ` spec${r.value === "arterial" ? "" : " spec-ven"}` : "";
      return `<td class="c ${dir}${spec}${hind}" data-find="${esc(r.id)}" title="${esc(row.full)} at ${clock(r.t)}${
        row.ref && !venousO2 ? ` · ref ${esc(row.ref[0])}–${esc(row.ref[1])}` : ""}${x.flag ? ` · ${esc(x.flag)}` : ""
        }${x.specimen ? ` · ${esc(x.specimen)} sample${venousO2 ? ", the arterial range does not apply" : ""}` : ""
        }${x.as_charted ? ` · in MIMIC ${esc(x.as_charted)}` : ""}${x.derived ? ` · ${esc(x.derived)}` : ""
        }${chartsApart() ? "" : " · click to show in the timeline"}">${esc(fmtVal(r.value))}${glyph}</td>`;
    }).join("");
    body.push(`<tr><th class="an" title="${esc(row.full)}">${esc(row.name)}${
      row.unit ? ` <span class="u">${esc(UNIT_TEXT[row.unit] ?? row.unit)}</span>` : ""}</th>
      <td class="rf">${row.ref ? `${esc(row.ref[0])}–${esc(row.ref[1])}` : ""}</td>${cells}</tr>`);
  }
  return `<div class="lab-wrap"><table class="lab-table">
      <thead><tr><th class="an">Analyte</th><th class="rf">Reference</th>${head}</tr></thead>
      <tbody>${body.join("")}</tbody></table></div>
    <p class="ov-foot">Specimen times, hours:minutes from ICU admission. The reference range is
      the laboratory's own; ↑ above it, ↓ below it, * flagged abnormal by the lab. Units as used in German ICUs:
      electrolytes, calcium, magnesium and phosphate in mmol/L, albumin, protein and fibrinogen in g/L (hover a value
      for MIMIC's own). A blood gas names its specimen in its first row where the record says.${chartsApart()
        ? "" : " Click a value to find it in the timeline."}${S.validation ? "" : " Shaded columns come after the decision time."}</p>`;
}

function wireOverview() {
  $("overview-dialog").addEventListener("click", (e) => {
    const tab = e.target.closest("[data-ov-tab]");
    if (tab) { overviewState().tab = tab.dataset.ovTab; return renderOverview(); }
    const range = e.target.closest("[data-ov-range]");
    if (range) { overviewState().range = range.dataset.ovRange; return renderOverview(); }
    const span = e.target.closest("[data-rec-span]");
    if (span) { overviewState().span = span.dataset.recSpan; return renderOverview(); }
    const cell = e.target.closest("[data-find]");
    // Oracle check: labs are not in the timeline, so there is nothing to find there
    if (cell && !chartsApart()) { $("overview-dialog").close(); revealRecord(cell.dataset.find); }
  });
  $("ov-body").addEventListener("mousemove", overviewHover);
  $("ov-body").addEventListener("mouseleave", () => {
    for (const tip of $("ov-body").querySelectorAll(".spark .tip")) tip.hidden = true;
    for (const xh of $("ov-body").querySelectorAll(".spark .xh")) xh.setAttribute("visibility", "hidden");
  });
  // Widths are measured, so a resized window redraws the charts.
  window.addEventListener("resize", () => {
    if ($("overview-dialog").open && overviewState().tab === "vitals") renderOverview();
  });
}

boot().catch((error) => fail(String(error)));
