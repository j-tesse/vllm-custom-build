/**
 * Effective time per task: drive `pi` (the coding agent) through small real
 * tasks against the served model, then validate the result.
 *
 * Each task is cases/agent/<id>/task.ts and runs in a fresh mkdtemp dir. It is
 * checked two ways, recorded separately:
 *  - outcome: is the filesystem/answer actually right? This decides `ok`.
 *  - process: were the tool calls sensible (read before edit, ran the test,
 *    didn't write anything for a read-only question)? Stored as `processOk`.
 * The time metric is wall time to `agent_settled`, split into tool time and
 * model time. Thinking vs answer volume comes from the assistant messages.
 *
 * pi runs with everything ambient disabled (no context files, skills,
 * extensions, MCP, prompt templates, project-local files), so runs measure the
 * model, not this machine's pi config. Model routing still comes from
 * ~/.pi/agent/models.json provider `vllm`, which `vllm.sh`'s sync_agent_models
 * keeps pointed at the running config.
 */
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, readdirSync, rmSync, existsSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { Metrics, ScenarioResult } from "../lib/record.ts";
import { mean, medianOf } from "../lib/stats.ts";
import { matches, type Ctx, type Suite } from "./types.ts";

const CASES_DIR = join(dirname(fileURLToPath(import.meta.url)), "..", "cases", "agent");
const PI_MODELS = join(homedir(), ".pi", "agent", "models.json");

export interface ToolCallRec {
  name: string;
  args: Record<string, any>;
  isError: boolean;
  durationMs: number | null;
  /** Seconds since spawn. */
  at: number;
}

export interface Trace {
  toolCalls: ToolCallRec[];
  turns: number;
  inputTokens: number;
  outputTokens: number;
  thinkingChars: number;
  textChars: number;
  finalText: string;
  /** Spawn → agent_settled (or process exit). */
  wallSec: number;
  /** Spawn → agent_start: pi's own startup, not the model's. */
  startupSec: number | null;
  /** Spawn → first tool execution. */
  firstToolSec: number | null;
  stopReason: string | null;
  error?: string;
}

export interface Check {
  name: string;
  kind: "outcome" | "process";
  ok: boolean;
  note?: string;
}

/** validate() may also return task-specific metrics (e.g. hiddenPassed/hiddenTotal), merged into the result. */
export interface Validation {
  checks: Check[];
  metrics?: Metrics;
  /** Extra data stored in the result's details (e.g. the files the agent changed). */
  details?: Record<string, unknown>;
}

export interface AgentTask {
  id: string;
  prompt: string;
  /** Build the fixture in an empty dir. */
  setup(dir: string): void;
  validate(dir: string, trace: Trace): Check[] | Validation;
  /**
   * For --selftest: put `dir` in the solved state and return the trace a
   * sensible agent would have produced. validate() must pass on it, and must
   * fail on the untouched fixture with an empty trace.
   */
  solve(dir: string): Partial<Trace>;
  /**
   * Hidden-test tasks only: apply the tempting caller-side patch. --selftest
   * requires it to pass the visible test but fail some hidden test, which
   * proves the hidden tests discriminate root-cause fixes from symptom fixes.
   */
  symptomPatch?(dir: string): void;
  /** Optional second wrong fix with the same selftest requirement (e.g. helper fixed but a caller's old compensation kept). */
  incompletePatch?(dir: string): void;
}

export const asValidation = (r: Check[] | Validation): Validation => (Array.isArray(r) ? { checks: r } : r);

export function emptyTrace(over: Partial<Trace> = {}): Trace {
  return {
    toolCalls: [], turns: 0, inputTokens: 0, outputTokens: 0, thinkingChars: 0, textChars: 0,
    finalText: "", wallSec: 0, startupSec: null, firstToolSec: null, stopReason: null, ...over,
  };
}

export async function loadTasks(): Promise<AgentTask[]> {
  if (!existsSync(CASES_DIR)) return [];
  const dirs = readdirSync(CASES_DIR, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => d.name).sort();
  const tasks: AgentTask[] = [];
  for (const d of dirs) tasks.push((await import(join(CASES_DIR, d, "task.ts"))).default as AgentTask);
  return tasks;
}

function piArgs(ctx: Ctx, prompt: string): string[] {
  const a = [
    "--mode", "json", "--no-session", "--provider", "vllm", "--model", ctx.model,
    "--no-context-files", "--no-skills", "--no-extensions", "--no-mcp", "--no-prompt-templates",
    "--no-approve", "--offline",
  ];
  if (ctx.effort) a.push("--thinking", ctx.effort === "none" ? "off" : ctx.effort); // pi's name for it
  a.push(prompt);
  return a;
}

/** Spawns pi in `cwd` and folds its JSONL event stream into a Trace. */
export function runPi(ctx: Ctx, cwd: string, prompt: string): Promise<Trace> {
  return new Promise((resolve) => {
    const t0 = performance.now();
    const now = () => (performance.now() - t0) / 1000;
    const tr = emptyTrace();
    const pending = new Map<string, ToolCallRec>();
    let settled = false;
    let stderr = "";

    const child = spawn("pi", piArgs(ctx, prompt), { cwd, stdio: ["ignore", "pipe", "pipe"] });
    const timer = setTimeout(() => {
      tr.error = `timeout after ${ctx.args.taskTimeout}s`;
      child.kill("SIGTERM");
      setTimeout(() => child.kill("SIGKILL"), 3000).unref();
    }, ctx.args.taskTimeout * 1000);

    const onEvent = (ev: any) => {
      switch (ev.type) {
        case "agent_start":
          tr.startupSec ??= now();
          break;
        case "turn_end":
          tr.turns++;
          break;
        case "tool_execution_start": {
          tr.firstToolSec ??= now();
          const rec: ToolCallRec = { name: ev.toolName, args: ev.args ?? {}, isError: false, durationMs: null, at: now() };
          pending.set(ev.toolCallId, rec);
          tr.toolCalls.push(rec);
          break;
        }
        case "tool_execution_end": {
          const rec = pending.get(ev.toolCallId);
          if (rec) { rec.isError = !!ev.isError; rec.durationMs = ev.durationMs ?? null; }
          break;
        }
        case "message_end": {
          const m = ev.message;
          if (m?.role !== "assistant") break;
          tr.inputTokens += m.usage?.input ?? 0;
          tr.outputTokens += m.usage?.output ?? 0;
          tr.stopReason = m.stopReason ?? null;
          if (m.stopReason === "error") tr.error = m.errorMessage ?? "assistant error";
          const texts: string[] = [];
          for (const c of m.content ?? []) {
            if (c.type === "thinking") tr.thinkingChars += (c.thinking ?? "").length;
            if (c.type === "text") { tr.textChars += (c.text ?? "").length; texts.push(c.text ?? ""); }
          }
          if (texts.length) tr.finalText = texts.join("\n");
          break;
        }
        case "agent_settled":
          if (!settled) { settled = true; tr.wallSec = now(); }
          break;
      }
    };

    // Strict LF framing per pi docs/json.md (readline would also split on U+2028).
    let buf = "";
    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (d: string) => {
      buf += d;
      let nl: number;
      while ((nl = buf.indexOf("\n")) !== -1) {
        const line = buf.slice(0, nl).replace(/\r$/, "");
        buf = buf.slice(nl + 1);
        if (!line) continue;
        try { onEvent(JSON.parse(line)); } catch { /* non-JSON noise */ }
      }
    });
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (d: string) => { stderr += d; });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (!settled) tr.wallSec = now();
      if (code !== 0 && !tr.error) tr.error = `pi exited ${code}: ${stderr.trim().slice(-400)}`;
      resolve(tr);
    });
  });
}

function preflight(ctx: Ctx): string | null {
  if (ctx.isDiffusion) return "diffusion model: pi sends an explicit temperature, which these models reject";
  let cfg: any;
  try {
    cfg = JSON.parse(readFileSync(PI_MODELS, "utf8"));
  } catch {
    return `cannot read ${PI_MODELS}`;
  }
  const p = cfg?.providers?.vllm;
  if (!p?.models?.some((m: any) => m.id === ctx.model))
    return `${ctx.model} is not in ${PI_MODELS} provider "vllm" (run vllm.sh so sync_agent_models adds it)`;
  if (typeof p.baseUrl === "string" && !p.baseUrl.includes(ctx.host))
    return `pi's vllm provider points at ${p.baseUrl}, not ${ctx.host}`;
  return null;
}

export function traceMetrics(t: Trace): Metrics {
  const toolSec = t.toolCalls.reduce((a, c) => a + (c.durationMs ?? 0), 0) / 1000;
  return {
    wallSec: t.wallSec,
    toolSec,
    modelSec: Math.max(0, t.wallSec - toolSec - (t.startupSec ?? 0)),
    startupSec: t.startupSec,
    firstToolSec: t.firstToolSec,
    turns: t.turns,
    toolCalls: t.toolCalls.length,
    toolErrors: t.toolCalls.filter((c) => c.isError).length,
    inputTokens: t.inputTokens,
    outputTokens: t.outputTokens,
    thinkingShare: t.thinkingChars + t.textChars ? t.thinkingChars / (t.thinkingChars + t.textChars) : null,
  };
}

export function verdict(checks: Check[]): { ok: boolean; processOk: boolean } {
  return {
    ok: checks.filter((c) => c.kind === "outcome").every((c) => c.ok),
    processOk: checks.filter((c) => c.kind === "process").every((c) => c.ok),
  };
}

export const agent: Suite = {
  name: "agent",

  async run(ctx) {
    const why = preflight(ctx);
    if (why) {
      ctx.log(`  skipped: ${why}`);
      // Diffusion models can't run this suite; any other reason is a fixable setup problem.
      if (!ctx.isDiffusion) process.exitCode = 1;
      return [];
    }
    const reps = ctx.args.reps > 0 ? ctx.args.reps : 1;
    const tasks = (await loadTasks()).filter((t) => matches(ctx.args.filter, t.id));
    const out: ScenarioResult[] = [];
    for (const task of tasks)
      for (let rep = 0; rep < reps; rep++) {
        const dir = mkdtempSync(join(tmpdir(), `bench-agent-${task.id}-`));
        const base: ScenarioResult = { suite: "agent", scenario: task.id, rep, ok: null, score: null, metrics: {} };
        try {
          task.setup(dir);
          const trace = await runPi(ctx, dir, task.prompt);
          const { checks, metrics: taskMetrics, details: taskDetails } = asValidation(task.validate(dir, trace));
          // Beside the dir, not in it: validate() has run, but the fixture stays as the agent left it.
          if (ctx.args.keep) writeFileSync(`${dir}.trace.json`, JSON.stringify({ trace, checks }, null, 1));
          const v = verdict(checks);
          const ok = v.ok && !trace.error;
          const m = { ...traceMetrics(trace), ...taskMetrics, processOk: v.processOk ? 1 : 0 };
          out.push({
            ...base, ok, score: ok ? 1 : 0, metrics: m, error: trace.error,
            details: {
              checks,
              tools: trace.toolCalls.map((c) => ({ name: c.name, args: c.args, isError: c.isError, durationMs: c.durationMs })),
              finalText: trace.finalText,
              ...taskDetails,
            },
          });
          const failed = checks.filter((c) => !c.ok);
          ctx.log(
            `  ${task.id.padEnd(20)} rep ${rep}  ${ok ? "PASS" : "FAIL"}${v.processOk ? "" : " (process)"}` +
            (m.hiddenTotal != null ? `  hidden ${m.hiddenPassed}/${m.hiddenTotal}` : "") +
            `  ${trace.wallSec.toFixed(1)}s  ${trace.turns} turns  ${trace.toolCalls.length} tools` +
            ` [${trace.toolCalls.map((c) => c.name).join(",")}]  ${trace.outputTokens} out tok` +
            (trace.error ? `\n    error: ${trace.error}` : "") +
            failed.map((c) => `\n    ✗ ${c.kind}: ${c.name}${c.note ? ` — ${c.note}` : ""}`).join(""),
          );
        } catch (e) {
          out.push({ ...base, ok: false, error: (e as Error).message });
          ctx.log(`  ${task.id}  ERROR: ${(e as Error).message}`);
        } finally {
          if (ctx.args.keep) ctx.log(`    kept ${dir} (trace: ${dir}.trace.json)`);
          else rmSync(dir, { recursive: true, force: true });
        }
      }
    return out;
  },

  /** passRate, plus median wall time over PASSING tasks = "effective time per task". */
  summarize(results) {
    const pass = results.filter((r) => r.ok);
    const hid = results.filter((r) => r.metrics.hiddenTotal != null);
    const hidTotal = hid.reduce((a, r) => a + (r.metrics.hiddenTotal as number), 0);
    return {
      // Pooled over hidden-test tasks: partial root-cause understanding, not just pass/fail.
      hiddenRate: hidTotal ? hid.reduce((a, r) => a + (r.metrics.hiddenPassed as number), 0) / hidTotal : null,
      passRate: results.length ? pass.length / results.length : null,
      processRate: mean(results.filter((r) => r.metrics.processOk != null).map((r) => r.metrics.processOk as number)),
      wallSecPass: medianOf(pass, (r) => r.metrics.wallSec),
      outputTokensPass: medianOf(pass, (r) => r.metrics.outputTokens),
      thinkingShare: medianOf(results, (r) => r.metrics.thinkingShare),
    };
  },
};
