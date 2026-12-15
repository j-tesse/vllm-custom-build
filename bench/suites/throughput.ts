/**
 * Prefill and decode throughput per scenario (prompt length × output length).
 *
 * Unlike bench-inference.ts (~70-token prompts, where TTFT is pure overhead),
 * prompts here go up to 32k tokens, so prefill is actually measured. Three
 * things make that honest:
 *  - A random nonce on the FIRST line defeats prefix caching. The delta of
 *    `vllm:prompt_tokens_cached` verifies it (`cachedTokens`, which should be 0).
 *  - Prompt length is calibrated with /tokenize, not guessed from word counts.
 *  - Decode length is pinned with min_tokens = max_tokens, so every rep decodes
 *    the same count whether or not the model wants to stop.
 *
 * Both client-side and server-side numbers are recorded. Client numbers
 * (prefillTps = promptTokens/TTFT) include HTTP, queueing and the first decode
 * step. Server numbers come from the request_{prefill,decode}_time histograms,
 * diffed around each request, and are null when other traffic hit the server
 * meanwhile (see serverDelta in lib/server.ts).
 *
 * ITL is measured per streamed CHUNK. With MTP one chunk carries several tokens,
 * so `tokensPerChunk` is stored alongside.
 */
import { randomUUID } from "node:crypto";
import { chat } from "../lib/chat.ts";
import type { Metrics, ScenarioResult } from "../lib/record.ts";
import { countTokens, serverDelta, snapshot } from "../lib/server.ts";
import { medianOf, percentile } from "../lib/stats.ts";
import { matches, type Ctx, type Suite } from "./types.ts";

const PROMPT_TARGETS = [128, 2048, 8192, 32768];
const OUTPUT_TARGETS = [64, 512];
const DEFAULT_REPS = 3;
// Room for the chat template, nonce and instruction on top of the filler.
const MARGIN = 512;

const label = (n: number) => (n >= 1024 ? `${n / 1024}k` : String(n));
export const scenarioName = (p: number, o: number) => `p${label(p)}-o${o}`;

// Deterministic filler: seeded PRNG over a word list. Varied enough that the
// tokenizer can't compress it into a few repeated tokens. Identical across runs
// and builds; only the nonce line differs.
const WORDS = (
  "system kernel buffer request latency memory driver thread queue cache page " +
  "block tensor layer weight scale token batch schedule engine worker graph " +
  "compile stream device host copy launch sync barrier atomic warp shared " +
  "global register spill fusion kernel epilogue prologue tile cluster load " +
  "store vector scalar matrix reduce gather scatter softmax norm rotary embed " +
  "decode prefill draft accept verify sample logits greedy beam window slide " +
  "the a of and to in is that for on with as by at from it this be are was"
).split(" ");

function filler(words: number, seed = 42): string {
  let s = seed >>> 0;
  const rnd = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32);
  const out: string[] = [];
  let sentence: string[] = [];
  for (let i = 0; i < words; i++) {
    sentence.push(WORDS[Math.floor(rnd() * WORDS.length)]);
    if (sentence.length >= 8 + Math.floor(rnd() * 10)) {
      out.push(sentence.join(" ") + ".");
      sentence = [];
    }
  }
  if (sentence.length) out.push(sentence.join(" ") + ".");
  return out.join(" ");
}

/** Filler text whose token count is within ~2% of `target`. Cached per run. */
const calibrated = new Map<number, string>();
async function fillerForTokens(ctx: Ctx, target: number): Promise<string> {
  const hit = calibrated.get(target);
  if (hit) return hit;
  let words = Math.round(target * 0.75);
  let text = filler(words);
  for (let i = 0; i < 4; i++) {
    const n = await countTokens(ctx.host, ctx.model, text);
    if (Math.abs(n - target) / target < 0.02) break;
    words = Math.max(1, Math.round((words * target) / n));
    text = filler(words);
  }
  calibrated.set(target, text);
  return text;
}

function promptFor(fill: string, outTokens: number): string {
  return (
    `Session ${randomUUID()}\n\n` +
    `NOTES:\n${fill}\n\n` +
    `Write a continuous technical essay of about ${Math.round(outTokens * 0.75)} words ` +
    `inspired by the notes above. Do not stop early.`
  );
}

async function runOne(ctx: Ctx, p: number, o: number, rep: number): Promise<ScenarioResult> {
  const scenario = scenarioName(p, o);
  const base: ScenarioResult = { suite: "throughput", scenario, rep, ok: null, score: null, metrics: {} };
  try {
    const fill = await fillerForTokens(ctx, p);
    const before = await snapshot(ctx.host);
    const r = await chat({
      host: ctx.host,
      model: ctx.model,
      messages: [{ role: "user", content: promptFor(fill, o) }],
      maxTokens: o,
      minTokens: o,
      greedy: !ctx.isDiffusion,
    });
    const after = await snapshot(ctx.host);
    const srv = serverDelta(before, after);

    const completion = r.completionTokens ?? 0;
    const promptTokens = r.promptTokens;
    const decodeWindow = r.ttft === null ? null : r.total - r.ttft;
    // Diffusion commits a whole canvas in one chunk: there's no decode phase to
    // time (bench-inference.ts measured "2.4M tok/s"), so leave it null.
    const decodeTps =
      !ctx.isDiffusion && decodeWindow && decodeWindow > 0 && completion > 1 ? (completion - 1) / decodeWindow : null;
    const uncached = promptTokens !== null && srv?.cachedTokens != null ? promptTokens - srv.cachedTokens : promptTokens;
    const gapsMs = r.chunkGaps.map((g) => g * 1000);

    const m: Metrics = {
      promptTokens,
      cachedTokens: srv?.cachedTokens ?? null,
      completionTokens: completion,
      reasoningTokens: r.reasoningTokens,
      ttft: r.ttft,
      total: r.total,
      prefillTps: promptTokens && r.ttft ? promptTokens / r.ttft : null,
      decodeTps,
      e2eTps: r.total > 0 ? completion / r.total : null,
      itlP50Ms: percentile(gapsMs, 50),
      itlP90Ms: percentile(gapsMs, 90),
      itlP99Ms: percentile(gapsMs, 99),
      tokensPerChunk: r.chunks ? completion / r.chunks : null,
      srvClean: srv ? (srv.clean ? 1 : 0) : null,
      srvPrefillSec: srv?.prefillSec ?? null,
      srvPrefillTps: srv?.prefillSec && uncached ? uncached / srv.prefillSec : null,
      srvDecodeSec: srv?.decodeSec ?? null,
      srvDecodeTps:
        !ctx.isDiffusion && srv?.decodeSec && completion > 1 ? (completion - 1) / srv.decodeSec : null,
      acceptLen: srv?.acceptLen ?? null,
      acceptRate: srv?.acceptRate ?? null,
      stepsPerCanvas: srv?.stepsPerCanvas ?? null,
    };
    // ok = the measurement is valid: full decode length, no cache hits.
    const ok = completion === o && !(m.cachedTokens && m.cachedTokens > 0);
    return { ...base, ok, metrics: m, details: { finishReason: r.finishReason } };
  } catch (e) {
    return { ...base, ok: false, error: (e as Error).message };
  }
}

const f = (x: number | null | undefined, d = 1) => (x == null ? "n/a" : x.toFixed(d));

export const throughput: Suite = {
  name: "throughput",

  async run(ctx) {
    const reps = ctx.args.reps > 0 ? ctx.args.reps : DEFAULT_REPS;
    const scenarios: [number, number][] = [];
    for (const p of PROMPT_TARGETS)
      for (const o of OUTPUT_TARGETS) {
        if (ctx.maxModelLen && p + o + MARGIN > ctx.maxModelLen) continue;
        if (matches(ctx.args.filter, scenarioName(p, o))) scenarios.push([p, o]);
      }

    // Discarded warmup: the first request of a run pays a one-off tax (see
    // bench-inference.ts WARMUP_PROMPT). Distinct text so it primes no prefix.
    await chat({
      host: ctx.host, model: ctx.model, greedy: !ctx.isDiffusion, maxTokens: 16,
      messages: [{ role: "user", content: "Reply with the single word: ready." }],
    }).catch((e) => ctx.log(`  warmup failed: ${e.message}`));

    ctx.log(
      "  scenario      rep  prompt  cached  TTFT(s)  prefill t/s  srv prefill  decode t/s  srv decode  ITL p50/p99 ms  tok/chunk",
    );
    const out: ScenarioResult[] = [];
    for (const [p, o] of scenarios)
      for (let rep = 0; rep < reps; rep++) {
        const r = await runOne(ctx, p, o, rep);
        out.push(r);
        const m = r.metrics;
        ctx.log(
          r.error
            ? `  ${r.scenario.padEnd(12)} ${String(rep).padStart(4)}  ERROR: ${r.error}`
            : `  ${r.scenario.padEnd(12)} ${String(rep).padStart(4)} ${f(m.promptTokens, 0).padStart(7)} ${f(m.cachedTokens, 0).padStart(7)}` +
              ` ${f(m.ttft, 3).padStart(8)} ${f(m.prefillTps, 0).padStart(12)} ${f(m.srvPrefillTps, 0).padStart(12)}` +
              ` ${f(m.decodeTps).padStart(11)} ${f(m.srvDecodeTps).padStart(11)}` +
              ` ${`${f(m.itlP50Ms)}/${f(m.itlP99Ms)}`.padStart(15)} ${f(m.tokensPerChunk, 2).padStart(10)}` +
              (m.srvClean === 0 ? "  (other traffic: srv n/a)" : "") +
              (m.cachedTokens ? "  (PREFIX CACHE HIT)" : "") +
              (m.completionTokens !== o ? `  (decoded ${m.completionTokens}/${o})` : ""),
        );
      }
    return out;
  },

  /** `<scenario>.<metric>` medians across reps, plus suite-wide decode median. */
  summarize(results) {
    const s: Metrics = {};
    const by = new Map<string, ScenarioResult[]>();
    for (const r of results) if (!r.error) by.set(r.scenario, [...(by.get(r.scenario) ?? []), r]);
    for (const [name, rs] of by)
      for (const k of ["prefillTps", "srvPrefillTps", "decodeTps", "srvDecodeTps", "ttft", "itlP50Ms", "itlP99Ms", "acceptLen"])
        s[`${name}.${k}`] = medianOf(rs, (r) => r.metrics[k]);
    s.decodeTps = medianOf(results, (r) => r.metrics.decodeTps);
    return s;
  },
};
