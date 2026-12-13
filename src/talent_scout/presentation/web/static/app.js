"use strict";

const dom = {
  form: document.getElementById("request-form"),
  input: document.getElementById("request-input"),
  approval: document.getElementById("approval-input"),
  user: document.getElementById("user-input"),
  runButton: document.getElementById("run-button"),
  progressPanel: document.getElementById("progress-panel"),
  progressList: document.getElementById("progress-list"),
  threadLabel: document.getElementById("thread-label"),
  interruptPanel: document.getElementById("interrupt-panel"),
  errorPanel: document.getElementById("error-panel"),
  briefPanel: document.getElementById("brief-panel"),
};

const session = { threadId: null, busy: false };

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "className") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat()) {
    if (child === undefined || child === null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function show(panel, visible = true) {
  panel.classList.toggle("hidden", !visible);
}

function safeUrl(url) {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.href : null;
  } catch {
    return null;
  }
}

function money(value, currency) {
  if (value === null || value === undefined) return "n/a";
  return `${currency} ${Math.round(value).toLocaleString("en-US")}`;
}

function percent(value) {
  return value === null || value === undefined ? "n/a" : `${Math.round(value * 100)}%`;
}

function setBusy(busy) {
  session.busy = busy;
  dom.runButton.disabled = busy;
  dom.runButton.textContent = busy ? "Working…" : "Run scout";
  dom.interruptPanel.querySelectorAll("button").forEach((button) => { button.disabled = busy; });
}

function logProgress(text, className) {
  dom.progressList.append(el("li", { className }, text));
  show(dom.progressPanel);
}

function showError(message) {
  dom.errorPanel.replaceChildren(el("strong", {}, "Something went wrong: "), message);
  show(dom.errorPanel);
}

async function streamEvents(url, body) {
  setBusy(true);
  show(dom.errorPanel, false);
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(typeof detail.detail === "string" ? detail.detail : `HTTP ${response.status}`);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary = buffer.indexOf("\n\n");
      while (boundary !== -1) {
        handleFrame(buffer.slice(0, boundary));
        buffer = buffer.slice(boundary + 2);
        boundary = buffer.indexOf("\n\n");
      }
    }
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(false);
  }
}

function handleFrame(frame) {
  const dataLine = frame.split("\n").find((line) => line.startsWith("data: "));
  if (!dataLine) return;
  const event = JSON.parse(dataLine.slice(6));
  session.threadId = event.thread_id || session.threadId;
  dom.threadLabel.textContent = session.threadId ? `· thread ${session.threadId.slice(0, 8)}` : "";
  switch (event.type) {
    case "started":
    case "progress":
      logProgress(event.message);
      break;
    case "interrupt":
      logProgress("Paused for your input.", "pause");
      renderInterrupt(event.interrupt);
      break;
    case "completed":
      logProgress("Brief ready.");
      renderBrief(event.brief, event.markdown);
      break;
    case "error":
      showError(event.message);
      break;
    default:
      break;
  }
}

function resume(response) {
  show(dom.interruptPanel, false);
  return streamEvents(`/api/runs/${session.threadId}/resume`, { response });
}

function renderInterrupt(payload) {
  if (payload.kind === "plan_review") renderPlanReview(payload);
  else renderClarification(payload);
  show(dom.interruptPanel);
  dom.interruptPanel.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderClarification(payload) {
  const inputs = {};
  const questions = payload.questions.map((question) => {
    const input = el("input", { type: "text", placeholder: "Type an answer or pick an option" });
    inputs[question.question_id] = input;
    const options = question.options.map((option) =>
      el("button", { type: "button", className: "chip", onclick: () => { input.value = option; } }, option));
    return el("div", { className: "question" },
      el("div", { className: "title" }, question.question),
      question.reason ? el("div", { className: "reason" }, question.reason) : null,
      options.length ? el("div", { className: "options" }, options) : null,
      input);
  });
  const submit = el("button", {
    type: "button",
    className: "primary",
    onclick: () => {
      const answers = Object.fromEntries(Object.entries(inputs).map(([id, input]) => [id, input.value.trim()]));
      logProgress(`You answered: ${Object.values(answers).filter(Boolean).join(" · ") || "(no answer)"}`);
      resume({ answers });
    },
  }, "Send answers");
  dom.interruptPanel.replaceChildren(
    el("h2", {}, `A few questions before searching (round ${payload.round_number} of ${payload.max_rounds})`),
    el("p", { className: "muted" }, `Request: "${payload.request_text}"`),
    ...questions,
    el("div", { className: "actions" }, submit));
}

function renderPlanReview(payload) {
  const plan = payload.plan;
  const fields = {
    primary: el("input", { type: "text", value: plan.primary_title }),
    variants: el("input", { type: "text", value: plan.title_variants.join(", ") }),
    location: el("input", { type: "text", value: plan.location || "" }),
    nationwide: el("input", { type: "checkbox", checked: !plan.location }),
    days: el("input", { type: "number", min: 1, max: 365, value: plan.max_days_old }),
    target: el("input", { type: "number", min: 10, max: 1000, value: plan.target_postings }),
  };
  const feedback = el("textarea", { placeholder: "Optional: describe how the plan should change, then ask for a revision" });

  const collectEdits = () => {
    const edits = {};
    const variants = fields.variants.value.split(",").map((v) => v.trim()).filter(Boolean);
    if (fields.primary.value.trim() && fields.primary.value.trim() !== plan.primary_title) edits.primary_title = fields.primary.value.trim();
    if (variants.join("|") !== plan.title_variants.join("|")) edits.title_variants = variants;
    if (fields.nationwide.checked && plan.location) edits.search_nationwide = true;
    else if (!fields.nationwide.checked && fields.location.value.trim() && fields.location.value.trim() !== (plan.location || "")) edits.location = fields.location.value.trim();
    if (Number(fields.days.value) !== plan.max_days_old) edits.max_days_old = Number(fields.days.value);
    if (Number(fields.target.value) !== plan.target_postings) edits.target_postings = Number(fields.target.value);
    return edits;
  };

  const approve = el("button", {
    type: "button",
    className: "primary",
    onclick: () => {
      const edits = collectEdits();
      const edited = Object.keys(edits).length > 0;
      logProgress(edited ? "You approved the plan with edits." : "You approved the plan.");
      resume(edited ? { action: "edit", edits } : { action: "approve" });
    },
  }, "Approve and search");
  const revise = payload.can_revise ? el("button", {
    type: "button",
    className: "secondary",
    onclick: () => {
      if (!feedback.value.trim()) { feedback.focus(); return; }
      logProgress(`You asked for a revision: ${feedback.value.trim()}`);
      resume({ action: "revise", feedback: feedback.value.trim() });
    },
  }, "Ask for a revision") : null;

  dom.interruptPanel.replaceChildren(
    el("h2", {}, "Review the search plan"),
    el("p", { className: "muted" }, plan.rationale || ""),
    el("div", { className: "grid-2" },
      el("div", {}, el("label", {}, "Primary title"), fields.primary),
      el("div", {}, el("label", {}, "Title variants (comma separated)"), fields.variants),
      el("div", {}, el("label", {}, `Location (${plan.country_code.toUpperCase()})`), fields.location,
        el("label", { className: "inline" }, fields.nationwide, "Search the whole country")),
      el("div", { className: "grid-2" },
        el("div", {}, el("label", {}, "Days back"), fields.days),
        el("div", {}, el("label", {}, "Target postings"), fields.target))),
    payload.can_revise ? el("div", {}, el("label", {}, "Revision feedback"), feedback) : null,
    el("div", { className: "actions" }, approve, revise));
}

function table(headers, rows, numeric = []) {
  return el("table", {},
    el("thead", {}, el("tr", {}, headers.map((h) => el("th", {}, h)))),
    el("tbody", {}, rows.map((row) => el("tr", {}, row.map((cell, i) =>
      el("td", { className: numeric.includes(i) ? "num" : null }, cell))))));
}

function card(value, caption) {
  return el("div", { className: "card" }, el("div", { className: "value" }, value), el("div", { className: "caption" }, caption));
}

function list(items, empty) {
  return items.length ? el("ul", { className: "plain" }, items.map((item) => el("li", {}, item))) : el("p", { className: "muted" }, empty);
}

function download(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = el("a", { href: url, download: name });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderBrief(brief, markdown) {
  const stats = brief.market_snapshot;
  const pay = stats.compensation;
  const outlook = brief.hiring_outlook;
  const recs = brief.recommendations;
  const notes = brief.run_notes;
  const outlookClass = outlook.rating === "Hard to fill" ? "Hard" : outlook.rating;
  const band = recs.salary_band
    ? `${money(recs.salary_band.minimum, recs.salary_band.currency)} – ${money(recs.salary_band.maximum, recs.salary_band.currency)} per year`
    : "Not enough disclosed pay";
  const markdownView = el("pre", { className: "markdown hidden" }, markdown || "");

  dom.briefPanel.replaceChildren(
    el("h2", {}, `Market brief: ${brief.role} in ${brief.location}`),
    el("div", { className: "actions" },
      el("button", { type: "button", className: "secondary", onclick: () => download("brief.json", JSON.stringify(brief, null, 2), "application/json") }, "Download JSON"),
      el("button", { type: "button", className: "secondary", onclick: () => download("brief.md", markdown || "", "text/markdown") }, "Download Markdown"),
      el("button", { type: "button", className: "secondary", onclick: () => markdownView.classList.toggle("hidden") }, "Toggle Markdown")),
    markdownView,
    el("div", { className: `outlook ${outlookClass}` },
      el("div", { className: "label" }, outlook.rating),
      el("div", { className: "reason" }, outlook.reason, " ", el("span", { className: `pill ${outlook.confidence}` }, `${outlook.confidence} confidence`))),
    el("p", {}, brief.summary),
    el("div", { className: "cards" },
      card(stats.demand.relevant_postings, "relevant postings analysed"),
      card(stats.demand.market_total_available ? stats.demand.market_total_available.toLocaleString("en-US") : "n/a", "Adzuna total for primary search"),
      card(pay.median ? money(pay.median, pay.currency) : "n/a", `median annual pay (n=${pay.sample_size})`),
      card(percent(pay.disclosure_rate), "postings disclosing pay"),
      card(stats.demand.distinct_employers, "distinct employers")),
    el("h3", {}, "Key insights"),
    table(["Insight", "Confidence", "Postings"], brief.insights.map((insight) => [
      el("div", {}, insight.finding, el("div", { className: "muted" }, insight.confidence_reason)),
      el("span", { className: `pill ${insight.confidence}` }, insight.confidence),
      insight.postings_count,
    ]), [2]),
    el("h3", {}, "Recommendations"),
    table(["Item", "Recommendation"], [
      ["Job title", `${recs.job_title}${recs.alternative_titles.length ? ` (also test: ${recs.alternative_titles.join(", ")})` : ""}`],
      ["Salary band", el("div", {}, band, el("div", { className: "muted" }, recs.salary_band ? recs.salary_band.basis : ""))],
      recs.converted_salary_band ? ["Converted band", `${money(recs.converted_salary_band.minimum, recs.converted_salary_band.currency)} – ${money(recs.converted_salary_band.maximum, recs.converted_salary_band.currency)} per year`] : null,
      ["Lead skills", recs.lead_skills.join(", ") || "n/a"],
      ["Why", recs.rationale],
    ].filter(Boolean)),
    el("h3", {}, "Most-requested skills"),
    stats.skills.top_skills.length
      ? table(["Skill", "Postings", "Share"], stats.skills.top_skills.map((skill) => [
        skill.name, skill.postings,
        el("div", {}, percent(skill.share), el("div", { className: "bar" }, el("span", { style: `width:${Math.round(skill.share * 100)}%` }))),
      ]), [1])
      : el("p", { className: "muted" }, "No skills were extracted."),
    el("h3", {}, "Top hiring employers"),
    table(["Employer", "Postings", "Share"], stats.demand.top_employers.map((e) => [e.name, e.postings, percent(e.share)]), [1]),
    el("h3", {}, "Run notes"),
    el("p", { className: "muted" },
      `${notes.posting_counts.fetched} fetched · ${notes.posting_counts.unique} unique · ${notes.posting_counts.analysed} analysed · ${notes.posting_counts.relevant} relevant · ${notes.fetch_attempts} fetch attempt(s) · plan: ${notes.plan_review || "n/a"}`),
    notes.clarifications.length
      ? table(["Question", "Answer"], notes.clarifications.map((c) => [c.question, c.answer]))
      : el("p", { className: "muted" }, "No clarifying questions were needed."),
    el("div", { className: "grid-2" },
      el("div", {}, el("strong", {}, "Assumptions"), list(notes.assumptions, "None.")),
      el("div", {}, el("strong", {}, "Warnings"), list([...notes.broaden_steps, ...notes.warnings], "None."))),
    el("h3", {}, "Sources"),
    table(["Title", "Company", "Location", "Posted"], brief.sources.slice(0, 15).map((s) => {
      const url = safeUrl(s.url);
      return [url ? el("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, s.title) : s.title, s.company || "", s.location || "", s.created_at ? s.created_at.slice(0, 10) : ""];
    })));
  show(dom.briefPanel);
  dom.briefPanel.scrollIntoView({ behavior: "smooth", block: "start" });
}

document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", () => { dom.input.value = button.dataset.example; dom.input.focus(); });
});

dom.user.value = localStorage.getItem("scout-user") || "default";

dom.form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (session.busy) return;
  const request = dom.input.value.trim();
  if (!request) return;
  localStorage.setItem("scout-user", dom.user.value.trim() || "default");
  session.threadId = null;
  dom.progressList.replaceChildren();
  show(dom.progressPanel, false);
  show(dom.interruptPanel, false);
  show(dom.briefPanel, false);
  streamEvents("/api/runs", {
    request,
    user_id: dom.user.value.trim() || "default",
    require_plan_approval: dom.approval.checked,
  });
});
