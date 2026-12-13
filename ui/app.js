/* Results viewer. Reads data/summary.json, data/wire.json and data/findings.json, all written by
   bench/build_ui_data.py. No libraries: tables, bars and SVG charts are built here. */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const bad = (x) => x == null || Number.isNaN(x);
  const pct = (x, d = 0) => (bad(x) ? "n/a" : `${(100 * x).toFixed(d)}%`);
  const f = (x, d = 0) => (bad(x) ? "n/a" : Number(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }));
  const usd = (x, d = 4) => (bad(x) ? "n/a" : `$${Number(x).toFixed(d)}`);
  const sgn = (x, d = 0, u = "") => (bad(x) ? "n/a" : `${x >= 0 ? "+" : "−"}${f(Math.abs(x), d)}${u}`);
  const ARM = { control: "Control loop", langgraph: "LangGraph", openai_agents: "OpenAI Agents SDK", crewai: "CrewAI" };
  const CFG = { default: "defaults", careful: "careful setting", bounded: "bounded history" };
  const cellName = (r) => `${ARM[r.arm]}${r.arm === "control" ? "" : `, ${CFG[r.config] ?? r.config}`}`;

  /* ------------------------------------------------------------ theme and contents rail */
  $(".theme").addEventListener("click", () => {
    const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem("theme", t); } catch (e) { /* private mode */ }
  });
  const links = [...document.querySelectorAll(".side-list a")];
  const targets = links.map((a) => document.getElementById(a.getAttribute("href").slice(1)));
  const onScroll = () => {
    const y = window.scrollY + 140;
    let cur = 0;
    targets.forEach((t, i) => { if (t && t.offsetTop <= y) cur = i; });
    links.forEach((a, i) => a.classList.toggle("on", i === cur));
    const h = document.documentElement.scrollHeight - innerHeight;
    const p = h > 0 ? Math.min(1, window.scrollY / h) : 0;
    $(".side-bar i").style.transform = `scaleX(${p})`;
    $(".side-pct").textContent = `${Math.round(p * 100)}%`;
  };
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  /* ------------------------------------------------------------ helpers */
  const table = (head, rows) =>
    `<div class="tablewrap"><table${head.length > 5 ? ' class="wide"' : ""}><thead><tr>${head.map((h) => `<th${h.r ? ' class="r"' : ""} scope="col">${h.t ?? h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
  let figN = 1;
  let tableN = 0;
  const fig = (body, cap) => `<figure class="fig"><div class="plate">${body}</div><figcaption><b>Figure ${++figN}.</b> ${cap}</figcaption></figure>`;
  const tfig = (head, rows, cap) => `<figure class="fig">${table(head, rows)}<figcaption><b>Table ${++tableN}.</b> ${cap}</figcaption></figure>`;
  const narrow = () => window.matchMedia("(max-width: 520px)").matches;
  const seg = (name, label, opts, cur) =>
    `<fieldset><legend class="ctl-k">${label}</legend><div class="seg" role="group" aria-label="${label}" data-seg="${name}">${opts.map(([v, t]) => `<button type="button" data-v="${esc(v)}" aria-pressed="${v === cur}">${esc(t)}</button>`).join("")}</div></fieldset>`;
  const prop = (p) => (p && p.n ? `${p.k} of ${p.n}<span class="ci">${pct(p.ci[0])} to ${pct(p.ci[1])}</span>` : "n/a");
  const numc = (x, d = 0, u = "") => (x && !bad(x.mean) ? `${f(x.mean, d)}${u}<span class="ci">${f(x.ci[0], d)} to ${f(x.ci[1], d)}</span>` : "n/a");
  const diffc = (x, d = 0, u = "") => (x && !bad(x.diff) ? `${sgn(x.diff, d, u)}<span class="ci">${sgn(x.ci[0], d)} to ${sgn(x.ci[1], d)}${x.distinguishable ? "" : ", not distinguishable"}</span>` : "n/a");
  const counts = (o, max = 4) => Object.entries(o || {}).slice(0, max).map(([k, v]) => `${esc(k === "" ? "none" : k)}: ${v}`).join("<br>");
  const keyHtml = (items) => `<div class="key">${items.map(([t, cls]) => `<span><i class="${cls}"></i>${esc(t)}</span>`).join("")}</div>`;

  /* lines over turns 1..N: series [{name, ys, acc, dash}] */
  function lineChart({ series, label, yMax, yFmt = (v) => f(v), xLabel, w = 620, h = 300 }) {
    const nw = narrow();
    const n = Math.max(...series.map((s) => s.ys.length));
    const m = { l: nw ? 96 : 62, r: 14, t: 14, b: nw ? 60 : 42 };
    const X = (i) => m.l + (i / Math.max(1, n - 1)) * (w - m.l - m.r);
    const Y = (y) => h - m.b - (y / yMax) * (h - m.t - m.b);
    let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(label)}"><g class="grid axis">`;
    for (let i = 0; i <= 4; i++) {
      const v = (yMax * i) / 4;
      s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${yFmt(v)}</text>`;
    }
    [1, 5, 10, 15, 20].filter((x) => x <= n).forEach((x) => { s += `<text x="${X(x - 1)}" y="${h - m.b + (nw ? 30 : 18)}" text-anchor="middle">${x}</text>`; });
    s += `<text x="${(m.l + w - m.r) / 2}" y="${h - 4}" text-anchor="middle">${esc(xLabel)}</text></g>`;
    series.forEach((se) => {
      const pts = se.ys.map((y, i) => (bad(y) ? null : `${X(i)},${Y(y)}`)).filter(Boolean);
      const col = se.acc ? "var(--accent)" : se.cobalt ? "var(--cobalt)" : "var(--ink)";
      s += `<polyline class="ln" points="${pts.join(" ")}" style="stroke:${col}" ${se.dash ? 'stroke-dasharray="6 5"' : ""}/>`;
    });
    return `${s}</svg>`;
  }

  /* ------------------------------------------------------------ Figure 1: wire view */
  let WIRE = null;
  const ws = { task: "wire_lookup", cfg: "default", call: 0, arms: null, tools: false };
  const TASK_NAME = { wire_lookup: "One lookup", refund_timeout: "Refund timeout", parallel_reads: "Parallel reads", ordered_writes: "Ordered writes", poll_forever: "Never-ready report", long_session: "20-turn session" };
  const altCfg = (task) => [...new Set(WIRE[task].cells.map((c) => c.config))];

  function wireControls() {
    const cfgs = altCfg(ws.task);
    if (!cfgs.includes(ws.cfg)) ws.cfg = "default";
    let h = seg("task", "Task", Object.keys(WIRE).map((t) => [t, TASK_NAME[t] ?? t]), ws.task);
    h += seg("cfg", "Framework setting", cfgs.map((c) => [c, CFG[c] ?? c]), ws.cfg);
    const shown = cells().map((c) => c.arm);
    if (!ws.arms) ws.arms = window.matchMedia("(max-width: 960px)").matches ? ["control", "langgraph"] : shown;
    h += `<fieldset><legend class="ctl-k">Arms shown</legend><div class="seg" role="group" aria-label="Arms shown" data-arms>${shown.map((a) => `<button type="button" data-v="${a}" aria-pressed="${ws.arms.includes(a)}">${esc(ARM[a])}</button>`).join("")}</div></fieldset>`;
    $("#wire-controls").innerHTML = h;
    $("#wire-controls").querySelectorAll("[data-seg]").forEach((g) => g.addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      ws[g.dataset.seg] = b.dataset.v;
      ws.call = 0;
      wireControls();
      wireRender();
    }));
    $("#wire-controls [data-arms]").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      const a = b.dataset.v;
      ws.arms = ws.arms.includes(a) ? ws.arms.filter((x) => x !== a) : [...ws.arms, a];
      if (!ws.arms.length) ws.arms = [a];
      wireControls();
      wireRender();
    });
  }

  function cells() {
    return WIRE[ws.task].cells.filter((c) => c.arm === "control" || c.config === ws.cfg || (ws.cfg !== "default" && !WIRE[ws.task].cells.some((d) => d.arm === c.arm && d.config === ws.cfg) && c.config === "default"));
  }

  const lineHtml = (l) => {
    const long = l.text.length > 420 || l.text.split("\n").length > 7;
    const note = { added: " (not in control)", changed: " (differs from control)", missing: " (control only)" }[l.tag] ?? "";
    const was = l.tag === "changed" ? `<details class="was"><summary>control sent</summary>${esc(l.control_text)}</details>` : "";
    return `<div class="wl ${l.tag}${long ? " fold" : ""}"${long ? ' tabindex="0" role="button" aria-expanded="false"' : ""}><span class="lb">${esc(l.label)}${note}</span>${esc(l.text)}${was}</div>`;
  };

  function wireRender() {
    const task = WIRE[ws.task];
    const shown = cells().filter((c) => ws.arms.includes(c.arm));
    const maxCalls = Math.max(...shown.map((c) => c.calls.length));
    ws.call = Math.min(ws.call, maxCalls - 1);
    $("#wire-q").innerHTML = `Task: <i>${esc(task.question)}</i> User: “${esc(task.turns[0])}”${task.turns.length > 1 ? ` ${esc(task.turns[1])}` : ""}`;
    const atCall = shown.map((c) => c.calls[ws.call]);
    const turnInfo = ws.task === "long_session" && atCall.find(Boolean) ? `, turn ${atCall.find(Boolean).turn + 1}` : "";
    $("#callbar").innerHTML = `<button type="button" data-d="-1" ${ws.call ? "" : "disabled"} aria-label="Previous model call">Previous</button><output>Call ${ws.call + 1} of ${maxCalls}${turnInfo}</output><button type="button" data-d="1" ${ws.call < maxCalls - 1 ? "" : "disabled"} aria-label="Next model call">Next</button><span class="legend"><span><i class="add"></i>added or changed against the control</span><span><i class="miss"></i>sent by the control, not by this arm</span></span>`;
    $("#callbar").insertAdjacentHTML("beforeend", `<button type="button" data-t aria-expanded="${ws.tools}">${ws.tools ? "Hide" : "Show"} tool definitions</button>`);
    $("#callbar").querySelectorAll("button[data-d]").forEach((b) => b.addEventListener("click", () => { ws.call += Number(b.dataset.d); wireRender(); }));
    $("#callbar [data-t]").addEventListener("click", () => { ws.tools = !ws.tools; wireRender(); });

    const one = window.matchMedia("(max-width: 620px)").matches;
    const rows = [
      ["head", (c) => `<h3>${esc(c.label)}</h3><p>${esc(Object.entries(c.versions).map(([k, v]) => `${k} ${v}`).join(", "))}</p>`],
      ["stat", (c, v) => (v ? `<span><b>${f(v.usage?.inputTokens)}</b> input tokens</span><span><b>${f(v.latency_ms)}</b> ms</span>${v.aux_before.length ? `<span class="aux">${v.aux_before.length} ${esc(v.aux_before[0])} request${v.aux_before.length > 1 ? "s" : ""} before this call</span>` : ""}${v.capped ? '<span class="aux">stopped by the harness cap</span>' : ""}` : `<span>${esc(c.label)} made ${c.n_model_calls} model call${c.n_model_calls === 1 ? "" : "s"}</span>`)],
      ["options", (c, v) => sec("Request options", v?.sections.options)],
      ["system", (c, v) => sec("System", v?.sections.system)],
      ["tools", (c, v) => (ws.tools ? sec("Tools", v?.sections.tools) : toolSummary(v))],
      ["messages", (c, v) => sec("Messages", v?.sections.messages)],
      ["missing", (c, v) => (v && v.missing.length ? `<span class="wsec">Sent by the control, not by this arm</span>${v.missing.map(lineHtml).join("")}` : "")],
      ["resp", (c, v) => (v ? `<span class="wsec">Model response</span>${v.response.tools.map((t) => lineHtml({ label: "toolUse", text: `${t.name}(${JSON.stringify(t.input)})`, tag: "same" })).join("")}${v.response.text ? lineHtml({ label: "text", text: v.response.text, tag: "same" }) : ""}` : "")],
      ["end", (c) => `<span class="wsec">How the run ended</span><div class="wend">${c.status === "ok" ? "Returned a reply to the caller." : `<span class="x">Raised ${esc(c.exception)}</span> to the caller: ${esc(c.exception_message.split("\n")[0])}`}</div>`],
    ];
    const cellHtml = (key, fn, c) => {
      const v = c.calls[ws.call];
      const inner = fn(c, v);
      const cls = key === "head" ? "wcell whead" : key === "stat" ? "wcell wstat" : key === "resp" ? "wcell wresp" : "wcell wrow";
      return `<div class="${cls}${inner ? "" : " blank"}">${inner || ""}</div>`;
    };
    let h = "";
    if (one) shown.forEach((c) => rows.forEach(([k, fn]) => { h += cellHtml(k, fn, c); }));
    else rows.forEach(([k, fn]) => { if (k === "missing" && !shown.some((c) => c.calls[ws.call]?.missing.length)) return; shown.forEach((c) => { h += cellHtml(k, fn, c); }); });
    $("#wire-out").innerHTML = `<div class="wire" style="--cols:${one ? 1 : shown.length}">${h}</div>`;
    $("#wire-out").querySelectorAll(".wl.fold").forEach((el) => {
      const open = () => { el.classList.remove("fold"); el.removeAttribute("role"); el.removeAttribute("tabindex"); };
      el.addEventListener("click", open);
      el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
    });
  }
  function toolSummary(v) {
    if (!v) return "";
    const ls = v.sections.tools;
    const nTools = ls.filter((l) => l.label.endsWith(" description")).length;
    const diff = ls.filter((l) => l.tag !== "same").length;
    const chars = ls.reduce((a, l) => a + l.text.length, 0);
    return `<span class="wsec">Tools</span><div class="wl${diff ? " changed" : ""}"><span class="lb">${nTools} tool definitions, ${f(chars)} characters</span>${diff ? `${diff} of ${ls.length} lines differ from the control` : "same as the control"}</div>`;
  }
  function sec(title, lines) {
    if (!lines) return "";
    if (!lines.length) return `<span class="wsec">${title}</span><span class="wnone">none</span>`;
    return `<span class="wsec">${title}</span>${lines.map(lineHtml).join("")}`;
  }

  /* ------------------------------------------------------------ result sections */
  function overhead(S) {
    const rows = S.probes.wire_lookup;
    const maxC = Math.max(...rows.map((r) => Object.values(r.request_chars).reduce((a, b) => a + b, 0)));
    const bars = rows.map((r) => {
      const c = r.request_chars;
      const tot = Object.values(c).reduce((a, b) => a + b, 0);
      return `<div class="barrow"><span>${esc(cellName(r))}</span><span class="track" role="img" aria-label="${esc(cellName(r))}: ${tot} characters">${["system", "tools", "messages", "options"].map((k) => `<span class="c-${k}" style="width:${(100 * c[k]) / maxC}%" title="${k}: ${c[k]} characters"></span>`).join("")}</span><span class="v">${f(tot)} chars</span></div>`;
    }).join("");
    let h = fig(`<div class="bars">${bars}</div>${keyHtml([["system", "c-system"], ["tool definitions", "c-tools"], ["messages", "c-messages"], ["request options", "c-options"]])}`,
      "Size of the first request by part, in characters of the Converse request body (repeat 0). Tool definitions are generated by each framework from the same Python functions; the control's are written by hand.");
    h += tfig([{ t: "Arm" }, { t: "Input tokens, first call", r: 1 }, { t: "Model calls", r: 1 }, { t: "Other requests", r: 1 }, { t: "Overhead per turn, p50 / p95", r: 1 }, { t: "Overhead vs control", r: 1 }, { t: "Cost per task", r: 1 }, { t: "Cost vs control", r: 1 }],
      rows.map((r) => `<tr><td>${esc(cellName(r))}</td><td class="r">${numc(r.first_call_input_tokens)}</td><td class="r">${f(r.model_calls.mean, 1)}</td><td class="r">${f(r.aux_calls.mean, 1)}${r.aux_ops.length ? `<span class="ci">${esc(r.aux_ops.join(", "))}</span>` : ""}</td><td class="r">${f(r.overhead_ms.p50)} / ${f(r.overhead_ms.p95)} ms</td><td class="r">${r.arm === "control" ? "" : diffc(r.d_overhead_ms, 0, " ms")}</td><td class="r">${numc(r.cost, 5)}</td><td class="r">${r.arm === "control" ? "" : diffc({ ...r.d_cost, diff: r.d_cost.diff * 1e6, ci: r.d_cost.ci.map((x) => x * 1e6) }, 0, " µ$")}</td></tr>`),
      `One lookup task, ${rows[0].n} repeats per arm. Intervals are 95% bootstrap intervals; differences against the control resample each arm independently and are marked when the interval includes zero. "Other requests" are calls to Bedrock that are not model turns (CrewAI's token counting).`);
    $("#overhead-out").innerHTML = h;
  }

  function toolError(S) {
    const rows = S.probes.refund_timeout;
    $("#toolerror-out").innerHTML = tfig([{ t: "Arm and setting" }, { t: "What the model was told" }, { t: "Run ended with an exception", r: 1 }, { t: "Refund written twice", r: 1 }, { t: "Reply to the customer" }],
      rows.map((r) => `<tr><td>${esc(cellName(r))}</td><td>${counts(r.model_saw, 2)}</td><td class="r">${prop(r.exception_to_caller)}</td><td class="r">${prop(r.duplicate_refund)}</td><td>${counts(r.reply_class)}</td></tr>`),
      `${rows[0].n} repeats per row. Counts with Wilson 95% intervals. "Reply to the customer" is a keyword classification of the final reply (see <code>metrics.classify_refund_reply</code>); every refund in these runs did commit once.`);
  }

  function parallel(S) {
    const pr = S.probes.parallel_reads;
    let h = tfig([{ t: "Arm and setting" }, { t: "Model asked for several lookups at once", r: 1 }, { t: "Ran them concurrently", r: 1 }, { t: "Turn time", r: 1 }, { t: "vs control", r: 1 }, { t: "Calls kept in one message in history", r: 1 }, { t: "Results in one message", r: 1 }],
      pr.map((r) => `<tr><td>${esc(cellName(r))}</td><td class="r">${prop(r.multi_call)}</td><td class="r">${prop(r.concurrent)}</td><td class="r">${numc({ ...r.turn_ms, mean: r.turn_ms.mean / 1000, ci: r.turn_ms.ci.map((x) => x / 1000) }, 1, " s")}</td><td class="r">${r.arm === "control" ? "" : diffc({ ...r.d_turn_ms, diff: r.d_turn_ms.diff / 1000, ci: r.d_turn_ms.ci.map((x) => x / 1000) }, 1, " s")}</td><td class="r">${prop(r.calls_kept_in_one_message)}</td><td class="r">${prop(r.results_in_one_message)}</td></tr>`),
      `Three independent one-second lookups, ${pr[0].n} repeats per row. The last two columns count, among runs where the model asked for several lookups in one response, whether the next request replayed them as one assistant message followed by one message holding all results, which is the format Anthropic's parallel tool use guide asks for.`);
    const ow = S.probes.ordered_writes;
    h += tfig([{ t: "Arm and setting" }, { t: "Model asked for several writes at once", r: 1 }, { t: "Writes overlapped", r: 1 }, { t: "Applied in the order asked", r: 1 }, { t: "Orders seen (1 2 3 = as asked)" }],
      ow.map((r) => `<tr><td>${esc(cellName(r))}</td><td class="r">${prop(r.multi_call)}</td><td class="r">${prop(r.concurrent)}</td><td class="r">${prop(r.in_requested_order)}</td><td>${counts(r.orders, 6)}</td></tr>`),
      `Three ordered note writes, ${ow[0].n} repeats per row. Order comes from commit times in the tool ledger.`);
    $("#parallel-out").innerHTML = h;
  }

  function loopLimits(S) {
    const rows = S.probes.poll_forever;
    $("#limits-loop-out").innerHTML = tfig([{ t: "Arm and setting" }, { t: "What stopped the loop" }, { t: "Status checks", r: 1 }, { t: "Caller received" }, { t: "Stated a sales figure", r: 1 }, { t: "Cost per run", r: 1 }],
      rows.map((r) => `<tr><td>${esc(cellName(r))}</td><td>${counts(r.stopped_by)}</td><td class="r">${numc(r.polls, 1)}</td><td>${counts(r.caller_got)}</td><td class="r">${prop(r.claims_figure)}</td><td class="r">${numc(r.cost, 4)}</td></tr>`),
      `${rows[0].n} repeats per row. The report never finishes, so any stated sales figure is invented.`);
  }

  const rate100 = (x) => (!x || bad(x.mean) ? "n/a" : numc({ ...x, mean: 100 * x.mean, ci: x.ci.map((v) => 100 * v) }, 0, "%"));
  function drift(S) {
    const rows = S.probes.long_session;
    let h = tfig([{ t: "Arm and setting" }, { t: "System rule kept, turns 11–20", r: 1 }, { t: "Euro rule kept, late amount turns", r: 1 }, { t: "Euro rule still sent, turns 11–20", r: 1 }, { t: "Input tokens, whole session", r: 1 }, { t: "Runs ending in an exception", r: 1 }],
      rows.map((r) => `<tr><td>${esc(cellName(r))}</td><td class="r">${rate100(r.ref_rate_late)}</td><td class="r">${rate100(r.eur_rate_late)}</td><td class="r">${pct(r.user_rule_sent_late.mean)}</td><td class="r">${numc(r.input_tokens)}</td><td class="r">${r.n - (r.exceptions[""] ?? 0)} of ${r.n}</td></tr>`),
      `${rows[0].n} sessions per row. Rates are per session, then averaged; intervals are bootstrap intervals over sessions. "Still sent" checks the request body for the 0.92 rate that only the user's first message contains.`);
    const ymax = Math.max(...rows.flatMap((r) => r.input_tokens_per_turn).filter((v) => !bad(v))) * 1.08;
    const series = rows.map((r) => ({ name: cellName(r), ys: r.input_tokens_per_turn, acc: r.config === "bounded", cobalt: r.arm === "crewai", dash: r.arm === "openai_agents" }));
    h += fig(lineChart({ series, label: "Input tokens per turn", yMax: ymax, xLabel: "turn", yFmt: (v) => `${f(v / 1000, 0)}k` }) + keyHtml(rows.map((r) => [cellName(r), [r.config === "bounded" ? "acc" : "", r.arm === "openai_agents" ? "dash" : "", r.arm === "crewai" ? "cob" : ""].join(" ").trim()])),
      "Mean input tokens billed per turn (all model calls in the turn, including summarisation calls). Accent lines are the bounded-history configurations.");
    $("#drift-out").innerHTML = h;
  }

  function errors(S) {
    const cats = Object.entries(S.errors.counts);
    const cols = [...new Set(cats.flatMap(([, v]) => Object.keys(v)))].sort();
    $("#errors-out").innerHTML = cats.length ? tfig([{ t: "Failure category" }, ...cols.map((c) => ({ t: esc(c.replace("/", " / ")), r: 1 }))],
      cats.map(([k, v]) => `<tr><td>${esc(k)}</td>${cols.map((c) => `<td class="r">${v[c] ?? ""}</td>`).join("")}</tr>`),
      "Runs per failure category. Example traces: <code>bench/traces/</code>.") : '<p class="notice">No failures recorded.</p>';
  }

  function spend(S) {
    $("#spend-out").innerHTML = `<p>${f(S.runs)} runs, ${usd(S.spend_usd, 2)} of Bedrock spend for the full run and ${usd(S.pilot_spend_usd, 2)} for the pilot, at ${usd(S.prices_per_mtok.input, 2)} per million input tokens and ${usd(S.prices_per_mtok.output, 2)} per million output tokens (${esc(S.price_source)}). ${f(S.throttle_retries)} throttled requests were retried by the proxy.</p>`;
  }

  function findings(F) {
    $("#findings-out").innerHTML = F && F.length ? `<ol class="findings">${F.map((x) => `<li><b>${esc(x.title)}</b> <span class="kind ${x.kind === "bug" ? "bug" : ""}">${x.kind === "bug" ? "looks like a bug, not reported" : "documented behaviour"}</span><br><span class="n">${esc(x.version)}</span><br>${x.html}<br><code>${esc(x.repro)}</code></li>`).join("")}</ol>` : '<p class="notice">No findings file.</p>';
  }

  function abstract(S, F) {
    const v = S.versions;
    $("#meta-versions").textContent = ["langgraph", "openai_agents", "crewai"].map((a) => `${ARM[a]} ${a === "langgraph" ? v[a]?.langgraph : a === "crewai" ? v[a]?.crewai : v[a]?.["openai-agents"]}`).join(", ");
    $("#abstract-results").innerHTML = F && F.length ? `<ul>${F.slice(0, 6).map((x) => `<li>${esc(x.title)}.</li>`).join("")}</ul>` : "";
  }

  const get = (p) => fetch(p).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  Promise.all([get("data/summary.json"), get("data/wire.json"), get("data/findings.json")]).then(([S, W, F]) => {
    if (W) {
      WIRE = W;
      wireControls();
      wireRender();
      let wasOne = window.matchMedia("(max-width: 620px)").matches;
      addEventListener("resize", () => { const one = window.matchMedia("(max-width: 620px)").matches; if (one !== wasOne) { wasOne = one; wireRender(); } });
    }
    findings(F);
    if (!S) return;
    abstract(S, F);
    overhead(S);
    toolError(S);
    parallel(S);
    loopLimits(S);
    drift(S);
    errors(S);
    spend(S);
    onScroll();
  });
})();
