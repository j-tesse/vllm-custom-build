#!/usr/bin/env -S node
/**
 * Benchmark framework entry point: conversation, smartness, review, agent and throughput suites
 * against a running vLLM server. See CLAUDE.md "bench/" and the doc comment at
 * the top of each suites/*.ts for what each one measures and why.
 *
 * Runs side by side with ../bench-inference.ts (the quick decode check, frozen
 * so its bench.jsonl history stays comparable). This writes
 * bench-results/suite.jsonl instead.
 *
 *     bench/run.ts                          # all suites
 *     bench/run.ts --suite throughput --reps 1 --filter p8k
 *     bench/run.ts --suite conversation     # unscored; prints each reply
 *     bench/run.ts --suite smartness --judge
 *     bench/run.ts --suite review --reps 3
 *     bench/run.ts --suite agent --thinking low
 *     bench/run.ts --tag b30 --suite all
 *     bench/run.ts --report [--suite agent] [--model Inkling]
 *     bench/run.ts --report --suite conversation   # replies side by side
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
import { describeLevels, groupLevels, probeLevels, resolveEffort } from "./lib/effort.ts";
import { report } from "./lib/report.ts";
import { RESULTS_FILE, saveRecord, type RunRecord, type ScenarioResult } from "./lib/record.ts";
import { detectDiffusion, detectModel, detectServerVersion } from "./lib/server.ts";
import { agent, asValidation, emptyTrace, loadTasks, verdict } from "./suites/agent.ts";
import { conversation, conversationIds, loadConversation, parseConversation } from "./suites/conversation.ts";
import {
  flagEverythingAnswer, loadReviewCases, parseFindings, perfectAnswer, review, scoreFindings, verifyCase,
} from "./suites/review.ts";
import { loadCases, referenceAnswer, scoreRubric } from "./suites/smartness.ts";
import { smartness } from "./suites/smartness.ts";
import { throughput } from "./suites/throughput.ts";
import type { Args, Ctx, Suite } from "./suites/types.ts";

// Registration order = run order. Conversations go first: short varied requests
// that also absorb first-request overhead. Then cheap correctness suites, before the
// long throughput sweep, so a broken model fails fast. bench.sh runs this list
// (--list-suites), so a suite registered here is picked up there automatically.
const SUITES: Suite[] = [conversation, smartness, review, agent, throughput];

function parseArgs(argv: string[]): Args {
  const a: Args = {
    host: "localhost:8000", model: null, tag: null, suites: SUITES.map((s) => s.name), reps: 0,
    filter: null, judge: false, thinking: null, save: true, report: false, selftest: false, taskTimeout: 300, keep: false,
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
    else if (x === "--keep") a.keep = true;
    else if (x === "--report") a.report = true;
    else if (x === "--selftest") a.selftest = true;
    else if (x === "--list-suites") {
      console.log(SUITES.map((s) => s.name).join("\n"));
      process.exit(0);
    }
    else if (x === "-h" || x === "--help") {
      console.log(
        `usage: bench/run.ts [--suite ${SUITES.map((s) => s.name).join(",")}|all] [--host H:P] [--model ID]\n` +
        "                    [--tag LABEL] [--reps N] [--filter SUBSTR] [--judge] [--thinking LEVEL]\n" +
        "                    [--task-timeout SEC] [--keep] [--no-save] [--report] [--selftest]\n" +
        "                    [--list-suites]\n\n" +
        "  --reps N        repetitions per scenario (default: throughput 3, others 1)\n" +
        "  --filter S      only scenarios/cases/tasks whose name contains S\n" +
        "  --judge         smartness: also self-grade with the model under test\n" +
        "  --thinking L    reasoning effort: " +
        SUITES.map((s) => `${s.name} ${s.defaultEffort ?? "-"}`).join(", ") + "\n" +
        "                  unless given; `default` sends none (the model's own default).\n" +
        "                  agent passes it to pi (unset: pi's own setting); throughput ignores it\n" +
        "  --keep          agent: leave fixture dirs in tmp (paths are logged)\n" +
        "  --report        print saved history (--suite / --model narrow it);\n" +
        "                  with --suite conversation alone, also prints the replies\n" +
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
 * with an empty trace and PASS (outcome and process) on its own solve().
 * Hidden-test tasks must also pass the visible but fail some hidden test after
 * their symptomPatch(). The
 * smartness rubric must score the reference answer high and a wrong one low.
 */
async function selftest(): Promise<boolean> {
  let good = true;
  const say = (ok: boolean, msg: string) => {
    if (!ok) good = false;
    console.log(`${ok ? "ok  " : "FAIL"}  ${msg}`);
  };
  for (const t of await loadTasks()) {
    const modes = [
      "untouched", "solved", ...(t.symptomPatch ? ["symptom"] as const : []), ...(t.incompletePatch ? ["incomplete"] as const : []),
    ];
    for (const mode of modes) {
      const dir = mkdtempSync(join(tmpdir(), `bench-selftest-${t.id}-`));
      try {
        t.setup(dir);
        if (mode === "symptom" || mode === "incomplete") {
          // Wrong fixes must fool the visible test but not the hidden ones;
          // otherwise the hidden tests don't measure root-cause fixing.
          (mode === "symptom" ? t.symptomPatch! : t.incompletePatch!)(dir);
          const { checks, metrics: m = {} } = asValidation(t.validate(dir, emptyTrace()));
          const pass = m.visiblePass === 1 && (m.hiddenPassed as number) < (m.hiddenTotal as number) && !verdict(checks).ok;
          say(pass, `agent/${t.id} ${mode} patch: visible ${m.visiblePass ? "passes" : "FAILS"}, hidden ${m.hiddenPassed}/${m.hiddenTotal} (must be < all)`);
          continue;
        }
        const trace = emptyTrace(mode === "solved" ? t.solve(dir) : {});
        const { checks, metrics: m } = asValidation(t.validate(dir, trace));
        const v = verdict(checks);
        const pass = mode === "solved" ? v.ok && v.processOk : !v.ok;
        const why = checks.filter((c) => c.ok !== (mode === "solved")).map((c) => c.name);
        const hidden = m?.hiddenTotal != null ? `  hidden ${m.hiddenPassed}/${m.hiddenTotal}` : "";
        say(pass, `agent/${t.id} ${mode}: ${mode === "solved" ? "passes" : "fails"}${hidden}` + (pass ? "" : `  (${why.join("; ")})`));
      } catch (e) {
        say(false, `agent/${t.id} ${mode}: threw ${(e as Error).message}`);
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    }
  }
  for (const c of loadCases()) {
    const ref = scoreRubric(c, referenceAnswer(c));
    say(ref.score >= 0.9, `smartness/${c.id} reference scores ${ref.score.toFixed(2)} (>= 0.9)` +
      (ref.misses.length ? `  missed: ${ref.misses.join(", ")}` : "") +
      (ref.penalties.length ? `  penalized: ${ref.penalties.join(", ")}` : ""));
    // A case's own selftest_wrong is the diagnosis its red herrings invite, so it
    // also proves the antiConcepts fire. The generic one only proves the concepts
    // don't match unrelated text.
    const wrong = scoreRubric(c, c.selftest_wrong ??
      "This change refactors the datetime imports and modernises the code for readability, and should " +
      "improve performance slightly.\n\n```commit\nUpdated imports.\n```");
    say(wrong.score < 0.3, `smartness/${c.id} wrong answer scores ${wrong.score.toFixed(2)} (< 0.3)` +
      (wrong.hits.length ? `  hit: ${wrong.hits.join(", ")}` : ""));
  }
  for (const id of conversationIds()) {
    try {
      say(true, `conversation/${id} parses (${loadConversation(id).messages.length} messages)`);
    } catch (e) {
      say(false, (e as Error).message);
    }
  }
  // The parser must reject cases that would ask the model something unintended.
  const head = "title: t\nprobes: p\n---\n";
  for (const [what, text] of [
    ["missing header", "User: hi"], ["Agent as last turn", `${head}User: hi\nAgent: hello`],
    ["two User turns in a row", `${head}User: hi\nUser: hello`], ["empty turn", `${head}User:`],
  ]) {
    let rejected = false;
    try { parseConversation("selftest", text); } catch { rejected = true; }
    say(rejected, `conversation parser rejects ${what}`);
  }
  // Effort probe against fake templates: aliases group, a rejecting template is reported, no default = unknown.
  const probed = await groupLevels(async (l) => (l === "high" ? null : ["default", "none"].includes(l) ? "off" : "on"));
  say(JSON.stringify(probed) === '{"groups":[["default","none"],["minimal","low","medium","xhigh","max"]],"unsupported":["high"]}',
    `effort probe groups levels: ${describeLevels(probed)}`);
  say((await groupLevels(async () => null)) === null, "effort probe: unrenderable default is unknown");
  say(resolveEffort(null, "high", probed) === "" && resolveEffort("high", "low", probed) === "high" &&
    resolveEffort(null, "medium", null) === "medium" && resolveEffort("default", "medium", probed) === "",
  "effort: rejected suite default is dropped, explicit --thinking wins, `default` sends none");
  // Review: metadata must point at the planted lines, and the scorer must reward
  // exactly the right answer and punish both silence and flag-everything.
  const scoreOf = (c: Parameters<typeof scoreFindings>[0], answer: string) => {
    const p = parseFindings(answer);
    return "findings" in p ? scoreFindings(c, p.findings) : null;
  };
  for (const c of loadReviewCases()) {
    const problems = verifyCase(c);
    say(!problems.length, `review/${c.id} planted lines match diff (${c.bugs.length} bugs, ${c.decoys.length} decoys)` +
      (problems.length ? `\n        ${problems.join("\n        ")}` : ""));
    for (const off of [0, 1, -3]) {
      const s = scoreOf(c, perfectAnswer(c, off));
      say(s?.f1 === 1, `review/${c.id} perfect answer${off ? ` (lines ${off > 0 ? "+" : ""}${off})` : ""} scores ${s?.f1.toFixed(2)} (= 1)`);
    }
    const far = scoreOf(c, perfectAnswer(c, 5));
    say(far?.f1 === 0, `review/${c.id} answer 5 lines off scores ${far?.f1.toFixed(2)} (= 0)`);
    const empty = scoreOf(c, "```json\n[]\n```");
    say(empty?.f1 === 0, `review/${c.id} empty answer scores ${empty?.f1.toFixed(2)} (= 0)`);
    say(parseFindings("Looks good to me!").hasOwnProperty("error"), `review/${c.id} prose-only answer is unparseable`);
    const all = scoreOf(c, flagEverythingAnswer(c));
    say(all != null && all.recall === 1 && (all.precision ?? 1) < 0.25,
      `review/${c.id} flag-every-added-line: recall ${all?.recall.toFixed(2)}, precision ${all?.precision?.toFixed(2)} (< 0.25), F1 ${all?.f1.toFixed(2)}`);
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
  const reasoningLevels = await probeLevels(args.host, info.id);
  const ctx: Omit<Ctx, "effort"> = {
    host: args.host, model: info.id, serverVersion, maxModelLen: info.maxModelLen, isDiffusion, args,
    log: (...m) => console.log(...m),
  };
  console.log(
    `bench: ${info.id} @ ${args.host}  vLLM ${serverVersion ?? "?"}  max_model_len ${info.maxModelLen ?? "?"}` +
    (isDiffusion ? "  [diffusion: no temperature, decode n/a]" : ""),
  );

  console.log(`reasoning levels (= same prompt): ${describeLevels(reasoningLevels)}`);
  if (args.thinking && reasoningLevels?.unsupported.includes(args.thinking))
    console.log(`warning: this model rejects --thinking ${args.thinking}; requests will fail`);

  const results: ScenarioResult[] = [];
  const effort: Record<string, string> = {};
  const summary: RunRecord["summary"] = {};
  for (const s of SUITES.filter((s) => args.suites.includes(s.name))) {
    // Throughput pins the decode length and never sends an effort; don't record one it didn't use.
    effort[s.name] = s === throughput ? "" : resolveEffort(args.thinking, s.defaultEffort, reasoningLevels);
    console.log(`\n=== ${s.name} ===${s === throughput ? "" : `  effort: ${effort[s.name] || "default"}`}`);
    if (args.thinking === null && s.defaultEffort && !effort[s.name])
      console.log(`  this model rejects effort ${s.defaultEffort}; using its own default`);
    const t0 = performance.now();
    const rs = await s.run({ ...ctx, effort: effort[s.name] });
    results.push(...rs);
    if (rs.length) summary[s.name] = s.summarize(rs);
    // Every scenario errored: nothing was measured, so don't let the caller read it as a pass.
    if (rs.length && rs.every((r) => r.error)) {
      console.log("  every scenario errored");
      process.exitCode = 1;
    }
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
      suites: args.suites, args: kept, effort, reasoningLevels, results, summary,
    });
    console.log(`\nAppended to ${RESULTS_FILE}  (--report to compare runs)`);
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
