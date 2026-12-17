/**
 * --report: one table per suite, one row per saved run. Works off the stored
 * per-scenario results (not only `summary`), so older runs re-render when the
 * report gains columns.
 */
import { scenarioName } from "../suites/throughput.ts";
import { formatLocalTs, loadRecords, RESULTS_FILE, type RunRecord, type ScenarioResult } from "./record.ts";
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
    ["when (local)", "tag", "model", ...cases, "reason tok", "wall s"],
    runs.map((r) => {
      const res = of(r, "smartness");
      const cell = (c: string) => {
        const rs = res.filter((x) => x.scenario === c);
        if (!rs.length) return "-";
        const j = mean(rs.map((x) => x.metrics.judgeScore).filter((x): x is number => x != null));
        return f(mean(rs.map((x) => x.metrics.score as number)), 2) + (j != null ? ` [${j.toFixed(2)}]` : "");
      };
      return [...runCols(r), ...cases.map(cell), f(medianOf(res, (x) => x.metrics.reasoningTokens), 0),
        f(medianOf(res, (x) => x.metrics.wallSec))];
    }),
  );
}

function reviewReport(runs: RunRecord[]): void {
  const cases = [...new Set(runs.flatMap((r) => of(r, "review").map((x) => x.scenario)))].sort();
  console.log("per case: mean F1 (bugs found/planted, false positives); no answer = unparseable or truncated, scores 0\n");
  table(
    ["when (local)", "tag", "model", ...cases, "recall", "prec", "reason tok", "wall s"],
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
      return [...runCols(r), ...cases.map(cell), f(mean(res.map((x) => x.metrics.recall as number)), 2),
        f(mean(res.map((x) => x.metrics.precision).filter((x): x is number => x != null)), 2),
        f(medianOf(res, (x) => x.metrics.reasoningTokens), 0), f(medianOf(res, (x) => x.metrics.wallSec))];
    }),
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
    ["when (local)", "tag", "model", "tasks", "pass", "hidden", "s/task", "out tok", "think%"],
    runs.map((r) => {
      const res = r.results.filter((x) => x.suite === "agent");
      const pass = res.filter((x) => x.ok);
      const hid = res.filter((x) => x.metrics.hiddenTotal != null);
      const hsum = (key: string) => hid.reduce((a, x) => a + (x.metrics[key] as number), 0);
      return [
        ...runCols(r),
        tasks.map((t) => mark(res.filter((x) => x.scenario === t))).join(""),
        `${pass.length}/${res.length}`,
        hid.length ? `${hsum("hiddenPassed")}/${hsum("hiddenTotal")}` : "-",
        f(medianOf(pass, (x) => x.metrics.wallSec)),
        f(medianOf(pass, (x) => x.metrics.outputTokens), 0),
        f((medianOf(res, (x) => x.metrics.thinkingShare) ?? NaN) * 100, 0),
      ];
    }),
    4,
  );
}

const REPORTS: Record<string, (runs: RunRecord[]) => void> = {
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
  }
}
