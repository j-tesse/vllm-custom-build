#!/usr/bin/env -S node
/**
 * Benchmark framework entry point: throughput, smartness and agent suites
 * against a running vLLM server. See CLAUDE.md "bench/" and the doc comment at
 * the top of each suites/*.ts for what each one measures and why.
 *
 * Runs side by side with ../bench-inference.ts (the quick decode check, frozen
 * so its bench.jsonl history stays comparable). This writes
 * bench-results/suite.jsonl instead.
 *
 *     bench/run.ts                          # all suites
 *     bench/run.ts --suite throughput --reps 1 --filter p8k
 *     bench/run.ts --suite smartness --judge
 *     bench/run.ts --suite agent --thinking low
 *     bench/run.ts --tag b30 --suite all
 *     bench/run.ts --report [--suite agent] [--model Inkling]
 *     bench/run.ts --selftest               # check validators; no server needed
 *
 * Requests are sequential and the server is assumed otherwise idle. Other
 * clients on :8000 (OpenClaw, omi, ...) skew timings. Server-side metrics
 * detect that per request and go null (srvClean=0), but client-side timings
 * can't tell.
 */
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { report } from "./lib/report.ts";
import { RESULTS_FILE, saveRecord, type RunRecord, type ScenarioResult } from "./lib/record.ts";
import { detectDiffusion, detectModel, detectServerVersion } from "./lib/server.ts";
import { agent, emptyTrace, loadTasks, verdict } from "./suites/agent.ts";
import { loadCases, scoreRubric } from "./suites/smartness.ts";
import { smartness } from "./suites/smartness.ts";
import { throughput } from "./suites/throughput.ts";
import type { Args, Ctx, Suite } from "./suites/types.ts";

// Registration order = run order. Cheap correctness suites run before the
// long throughput sweep so a broken model fails fast.
const SUITES: Suite[] = [smartness, agent, throughput];

function parseArgs(argv: string[]): Args {
  const a: Args = {
    host: "localhost:8000", model: null, tag: null, suites: SUITES.map((s) => s.name), reps: 0,
    filter: null, judge: false, thinking: "", save: true, report: false, selftest: false, taskTimeout: 300,
  };
  for (let i = 0; i < argv.length; i++) {
    const x = argv[i];
    const next = () => argv[++i];
    if (x === "--host") a.host = next();
    else if (x === "--model") a.model = next();
    else if (x === "--tag") a.tag = next();
    else if (x === "--suite") {
      const v = next();
      a.suites = v === "all" ? SUITES.map((s) => s.name) : v.split(",");
    } else if (x === "--reps") a.reps = parseInt(next(), 10);
    else if (x === "--filter") a.filter = next();
    else if (x === "--judge") a.judge = true;
    else if (x === "--thinking") a.thinking = next();
    else if (x === "--task-timeout") a.taskTimeout = parseInt(next(), 10);
    else if (x === "--no-save") a.save = false;
    else if (x === "--report") a.report = true;
    else if (x === "--selftest") a.selftest = true;
    else if (x === "-h" || x === "--help") {
      console.log(
        `usage: bench/run.ts [--suite ${SUITES.map((s) => s.name).join(",")}|all] [--host H:P] [--model ID]\n` +
        "                    [--tag LABEL] [--reps N] [--filter SUBSTR] [--judge] [--thinking LEVEL]\n" +
        "                    [--task-timeout SEC] [--no-save] [--report] [--selftest]\n\n" +
        "  --reps N        repetitions per scenario (default: throughput 3, others 1)\n" +
        "  --filter S      only scenarios/cases/tasks whose name contains S\n" +
        "  --judge         smartness: also self-grade with the model under test\n" +
        "  --thinking L    agent: pi --thinking level (default: pi's own setting)\n" +
        "  --report        print saved history (--suite / --model narrow it)\n" +
        "  --selftest      sanity-check task validators and rubrics; no server needed\n" +
        `  results: ${RESULTS_FILE}`,
      );
      process.exit(0);
    } else throw new Error(`unknown argument: ${x}`);
  }
  const unknown = a.suites.filter((s) => !SUITES.some((x) => x.name === s));
  if (unknown.length) throw new Error(`unknown suite(s): ${unknown.join(", ")}`);
  return a;
}

/**
 * Validators are code too. Each agent task must FAIL on its untouched fixture
 * with an empty trace and PASS (outcome and process) on its own solve(). The
 * smartness rubric must score the reference answer high and a wrong one low.
 */
async function selftest(): Promise<boolean> {
  let good = true;
  const say = (ok: boolean, msg: string) => {
    if (!ok) good = false;
    console.log(`${ok ? "ok  " : "FAIL"}  ${msg}`);
  };
  for (const t of await loadTasks()) {
    for (const mode of ["untouched", "solved"] as const) {
      const dir = mkdtempSync(join(tmpdir(), `bench-selftest-${t.id}-`));
      try {
        t.setup(dir);
        const trace = emptyTrace(mode === "solved" ? t.solve(dir) : {});
        const checks = t.validate(dir, trace);
        const v = verdict(checks);
        const pass = mode === "solved" ? v.ok && v.processOk : !v.ok;
        const why = checks.filter((c) => c.ok !== (mode === "solved")).map((c) => c.name);
        say(pass, `agent/${t.id} ${mode}: ${mode === "solved" ? "passes" : "fails"}` + (pass ? "" : `  (${why.join("; ")})`));
      } catch (e) {
        say(false, `agent/${t.id} ${mode}: threw ${(e as Error).message}`);
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    }
  }
  for (const c of loadCases()) {
    const ref = scoreRubric(c, `${c.reference_why}\n\n\`\`\`commit\n${c.reference_commit}\n\`\`\``);
    say(ref.score >= 0.9, `smartness/${c.id} reference scores ${ref.score.toFixed(2)} (>= 0.9)` +
      (ref.misses.length ? `  missed: ${ref.misses.join(", ")}` : ""));
    const wrong = scoreRubric(c,
      "This change refactors the datetime imports and modernises the code for readability, and should " +
      "improve performance slightly.\n\n```commit\nUpdated imports.\n```");
    say(wrong.score < 0.3, `smartness/${c.id} wrong answer scores ${wrong.score.toFixed(2)} (< 0.3)`);
  }
  return good;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.report) return report(args.suites, args.model);
  if (args.selftest) {
    if (!(await selftest())) process.exit(1);
    return;
  }

  const info = await detectModel(args.host, args.model);
  const serverVersion = await detectServerVersion(args.host);
  const isDiffusion = await detectDiffusion(args.host);
  const ctx: Ctx = {
    host: args.host, model: info.id, serverVersion, maxModelLen: info.maxModelLen, isDiffusion, args,
    log: (...m) => console.log(...m),
  };
  console.log(
    `bench: ${info.id} @ ${args.host}  vLLM ${serverVersion ?? "?"}  max_model_len ${info.maxModelLen ?? "?"}` +
    (isDiffusion ? "  [diffusion: no temperature, decode n/a]" : ""),
  );

  const results: ScenarioResult[] = [];
  const summary: RunRecord["summary"] = {};
  for (const s of SUITES.filter((s) => args.suites.includes(s.name))) {
    console.log(`\n=== ${s.name} ===`);
    const t0 = performance.now();
    const rs = await s.run(ctx);
    results.push(...rs);
    if (rs.length) summary[s.name] = s.summarize(rs);
    const sum = Object.entries(summary[s.name] ?? {})
      .filter(([key]) => !key.includes("."))
      .map(([key, v]) => `${key} ${v == null ? "n/a" : Number(v).toFixed(2)}`)
      .join("  ");
    console.log(`  → ${sum || "no results"}  (${((performance.now() - t0) / 1000).toFixed(0)}s)`);
  }

  if (args.save && results.length) {
    const { save: _s, report: _r, selftest: _t, ...kept } = args;
    saveRecord({
      schema: 1, ts: new Date().toISOString(), tag: args.tag, host: args.host, model: info.id, serverVersion,
      suites: args.suites, args: kept, results, summary,
    });
    console.log(`\nAppended to ${RESULTS_FILE}  (--report to compare runs)`);
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
