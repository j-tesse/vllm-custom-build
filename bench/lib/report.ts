/**
 * --report: one table per suite, one row per saved run. Works off the stored
 * per-scenario results (not only `summary`), so older runs re-render when the
 * report gains columns.
 */
import { indent, responseTokens, type ConversationDetails } from "../suites/conversation.ts";
import { scenarioName } from "../suites/throughput.ts";
import { effortOf, formatLocalTs, loadRecords, RESULTS_FILE, type RunRecord, type ScenarioResult } from "./record.ts";
import { mean, medianOf } from "./stats.ts";

const f = (x: number | null | undefined, d = 1) => (x == null || !Number.isFinite(x) ? "-" : x.toFixed(d));
const k = (x: number | null | undefined) => (x == null ? "-" : x >= 1000 ? `${(x / 1000).toFixed(1)}k` : x.toFixed(0));

function table(head: string[], rows: string[][], leftCols = 3): void {
  const w = head.map((h, i) => Math.max(h.length, ...rows.map((r) => r[i].length)));
  const line = (cells: string[]) => cells.map((c, i) => (i < leftCols ? c.padEnd(w[i]) : c.padStart(w[i]))).join("  ").trimEnd();
  console.log(line(head));
  console.log("-".repeat(w.reduce((a, b) => a + b + 2, -2)));
  for (const r of rows) console.log(line(r));
}

const runCols = (r: RunRecord) => [
  formatLocalTs(r.ts),
  r.tag ?? r.serverVersion ?? "-",
  r.model.length > 30 ? r.model.slice(0, 29) + "…" : r.model,
];

/** "default" = none sent. */
const effortCol = (r: RunRecord, suite: string) => effortOf(r, suite) || "default";

const of = (r: RunRecord, suite: string) => r.results.filter((x) => x.suite === suite && !x.error);

function throughputReport(runs: RunRecord[]): void {
  // Columns are the union of scenarios seen, in canonical order.
  const all = new Set(runs.flatMap((r) => of(r, "throughput").map((x) => x.scenario)));
  const order = [128, 2048, 8192, 32768].flatMap((p) => [64, 512].map((o) => scenarioName(p, o)));
  const scen = order.filter((s) => all.has(s));
  console.log("prefill tok/s (server-side where available, else client) / decode tok/s — median over reps\n");
  table(
    ["when (local)", "tag", "model", ...scen, "accept"],
    runs.map((r) => {
      const res = of(r, "throughput");
      const cell = (s: string) => {
        const rs = res.filter((x) => x.scenario === s);
        if (!rs.length) return "-";
        const pre = medianOf(rs, (x) => x.metrics.srvPrefillTps) ?? medianOf(rs, (x) => x.metrics.prefillTps);
        return `${k(pre)} / ${f(medianOf(rs, (x) => x.metrics.decodeTps))}`;
      };
      return [...runCols(r), ...scen.map(cell), f(medianOf(res, (x) => x.metrics.acceptLen), 2)];
    }),
  );
}

function smartnessReport(runs: RunRecord[]): void {
  const cases = [...new Set(runs.flatMap((r) => of(r, "smartness").map((x) => x.scenario)))].sort();
  console.log("rubric score (0-1) [self-judge] per case; reasoning tokens and wall time are medians\n");
  table(
    ["when (local)", "tag", "model", "effort", ...cases, "reason tok", "wall s"],
    runs.map((r) => {
      const res = of(r, "smartness");
      const cell = (c: string) => {
        const rs = res.filter((x) => x.scenario === c);
        if (!rs.length) return "-";
        const j = mean(rs.map((x) => x.metrics.judgeScore).filter((x): x is number => x != null));
        return f(mean(rs.map((x) => x.metrics.score as number)), 2) + (j != null ? ` [${j.toFixed(2)}]` : "");
      };
      return [...runCols(r), effortCol(r, "smartness"), ...cases.map(cell), f(medianOf(res, (x) => x.metrics.reasoningTokens), 0),
        f(medianOf(res, (x) => x.metrics.wallSec))];
    }),
    4,
  );
}

function reviewReport(runs: RunRecord[]): void {
  const cases = [...new Set(runs.flatMap((r) => of(r, "review").map((x) => x.scenario)))].sort();
  console.log("per case: mean F1 (bugs found/planted, false positives); no answer = unparseable or truncated, scores 0\n");
  table(
    ["when (local)", "tag", "model", "effort", ...cases, "recall", "prec", "reason tok", "wall s"],
    runs.map((r) => {
      const res = of(r, "review");
      const cell = (c: string) => {
        const rs = res.filter((x) => x.scenario === c);
        if (!rs.length) return "-";
        if (rs.every((x) => x.metrics.findings == null)) return "0.00 (no answer)";
        const found = mean(rs.map((x) => (x.metrics.recall as number) * (x.metrics.bugs as number)));
        return `${f(mean(rs.map((x) => x.metrics.score as number)), 2)} (${f(found, 0)}/${rs[0].metrics.bugs}, ` +
          `${f(mean(rs.map((x) => x.metrics.falsePositives).filter((x): x is number => x != null)), 0)}fp)`;
      };
      return [...runCols(r), effortCol(r, "review"), ...cases.map(cell), f(mean(res.map((x) => x.metrics.recall as number)), 2),
        f(mean(res.map((x) => x.metrics.precision).filter((x): x is number => x != null)), 2),
        f(medianOf(res, (x) => x.metrics.reasoningTokens), 0), f(medianOf(res, (x) => x.metrics.wallSec))];
    }),
    4,
  );
}

function agentReport(runs: RunRecord[]): void {
  const tasks = [...new Set(runs.flatMap((r) => r.results.filter((x) => x.suite === "agent").map((x) => x.scenario)))].sort();
  console.log("per task: ✓ pass / ✗ fail / ~ passed outcome but not process checks; time = median wall s of passing tasks;\n" +
    "hidden = hidden tests passed/total, pooled over hidden-test tasks\n");
  console.log(`tasks: ${tasks.map((t, i) => `${i + 1}=${t}`).join("  ")}\n`);
  const mark = (rs: ScenarioResult[]) =>
    !rs.length ? "·" : rs.every((x) => x.ok) ? (rs.every((x) => x.metrics.processOk === 1) ? "✓" : "~") : "✗";
  table(
    ["when (local)", "tag", "model", "effort", "tasks", "pass", "hidden", "s/task", "out tok", "think%"],
    runs.map((r) => {
      const res = r.results.filter((x) => x.suite === "agent");
      const pass = res.filter((x) => x.ok);
      const hid = res.filter((x) => x.metrics.hiddenTotal != null);
      const hsum = (key: string) => hid.reduce((a, x) => a + (x.metrics[key] as number), 0);
      return [
        ...runCols(r),
        effortCol(r, "agent"),
        tasks.map((t) => mark(res.filter((x) => x.scenario === t))).join(""),
        `${pass.length}/${res.length}`,
        hid.length ? `${hsum("hiddenPassed")}/${hsum("hiddenTotal")}` : "-",
        f(medianOf(pass, (x) => x.metrics.wallSec)),
        f(medianOf(pass, (x) => x.metrics.outputTokens), 0),
        f((medianOf(res, (x) => x.metrics.thinkingShare) ?? NaN) * 100, 0),
      ];
    }),
    5,
  );
}

function conversationReport(runs: RunRecord[]): void {
  const ids = [...new Set(runs.flatMap((r) => of(r, "conversation").map((x) => x.scenario)))].sort();
  console.log("unscored; words per reply (✂ = truncated or empty). Read the replies with: --report --suite conversation\n");
  console.log(`conversations: ${ids.map((t, i) => `${i + 1}=${t}`).join("  ")}\n`);
  table(
    ["when (local)", "tag", "model", "effort", ...ids.map((_, i) => String(i + 1)), "reason tok", "resp tok", "wall s"],
    runs.map((r) => {
      const res = of(r, "conversation");
      const cell = (id: string) => {
        const rs = res.filter((x) => x.scenario === id);
        return rs.length ? f(medianOf(rs, (x) => x.metrics.words), 0) + (rs.some((x) => !x.ok) ? "✂" : "") : "-";
      };
      return [...runCols(r), effortCol(r, "conversation"), ...ids.map(cell), f(medianOf(res, (x) => x.metrics.reasoningTokens), 0),
        f(medianOf(res, (x) => responseTokens(x.metrics)), 0),
        f(medianOf(res, (x) => x.metrics.wallSec))];
    }),
    4,
  );
}

/** Every conversation with each model's latest reply under it. */
function conversationReplies(runs: RunRecord[]): void {
  const latest = new Map<string, { run: RunRecord; reps: ScenarioResult[] }>();
  const ids = new Set<string>();
  for (const run of runs)
    for (const x of of(run, "conversation")) {
      ids.add(x.scenario);
      const key = `${x.scenario}\n${run.model}`;
      const cur = latest.get(key);
      if (cur?.run === run) cur.reps.push(x);
      else latest.set(key, { run, reps: [x] });
    }
  for (const id of [...ids].sort()) {
    const entries = [...latest].filter(([key]) => key.startsWith(`${id}\n`)).map(([, v]) => v);
    // Show the newest wording; a reply to an older one is labelled, since it answered something else.
    const newest = entries.reduce((a, b) => (b.run.ts > a.run.ts ? b : a)).reps[0].details as ConversationDetails;
    const asked = JSON.stringify(newest.messages);
    console.log(`\n${"=".repeat(80)}\n${id}: ${newest.title}\nLook for: ${newest.probes}\n`);
    for (const m of newest.messages) console.log(indent(`${m.role}: ${m.content}`, "  | "));
    for (const { run, reps } of entries)
      for (const x of reps) {
        const d = x.details as ConversationDetails;
        console.log(`\n--- ${run.model}  ${run.tag ?? ""}  ${formatLocalTs(run.ts)}  effort ${effortCol(run, "conversation")}  ${x.metrics.words} words` +
          `  ${f(x.metrics.reasoningTokens, 0)} reasoning + ${f(responseTokens(x.metrics), 0)} response tok` +
          (reps.length > 1 ? `  rep ${x.rep}` : "") + (x.ok ? "" : "  (TRUNCATED or empty)") +
          (JSON.stringify(d.messages) === asked ? "" : "  (answered an older version of this conversation)") +
          `\n${indent(d.answer || "(empty reply)")}`);
      }
  }
}

const REPORTS: Record<string, (runs: RunRecord[]) => void> = {
  conversation: conversationReport,
  throughput: throughputReport,
  smartness: smartnessReport,
  review: reviewReport,
  agent: agentReport,
};

export function report(suites: string[], model: string | null): void {
  const records = loadRecords().filter((r) => !model || r.model.includes(model));
  if (!records.length) {
    console.log(`No saved results${model ? ` for model matching "${model}"` : ""} in ${RESULTS_FILE}`);
    return;
  }
  console.log(`${records.length} run(s) from ${RESULTS_FILE}`);
  for (const s of suites) {
    const runs = records.filter((r) => r.results.some((x) => x.suite === s));
    if (!runs.length) continue;
    console.log(`\n=== ${s} ===`);
    REPORTS[s]?.(runs);
    // Full replies would drown the other tables, so only when asked for alone.
    if (s === "conversation" && suites.length === 1) conversationReplies(runs);
  }
}
