/**
 * Server discovery and Prometheus scraping for a running vLLM OpenAI server.
 *
 * Deliberately a COPY of the equivalents in ../../bench-inference.ts, not an
 * import: that script is kept frozen alongside this framework so its
 * bench.jsonl history stays comparable. Fix bugs in both places.
 */

export interface ModelInfo {
  id: string;
  maxModelLen: number | null;
}

export async function detectModel(host: string, want: string | null): Promise<ModelInfo> {
  const r = await fetch(`http://${host}/v1/models`);
  if (!r.ok) throw new Error(`GET /v1/models: HTTP ${r.status}`);
  const data = await r.json();
  const m = want ? data.data.find((x: any) => x.id === want) : data.data[0];
  if (!m) throw new Error(`model ${want} not served by ${host}`);
  return { id: m.id, maxModelLen: typeof m.max_model_len === "number" ? m.max_model_len : null };
}

// vLLM serves /version; other OpenAI-compatible servers 404 → unknown, not an error.
export async function detectServerVersion(host: string): Promise<string | null> {
  try {
    const r = await fetch(`http://${host}/version`);
    if (!r.ok) return null;
    const data = await r.json();
    return typeof data?.version === "string" ? data.version : null;
  } catch {
    return null;
  }
}

/** vLLM's /tokenize. Used to calibrate filler prompts to a token target. */
/**
 * Token count via /tokenize. vLLM takes `prompt` and returns `count`;
 * llama.cpp takes `content`, returns `tokens[]`, and answers a vLLM-shaped body
 * with `{"tokens":[]}`. That 0 once made calibration produce an empty filler, so
 * every throughput prompt was ~65 tokens. Throws rather than return a non-count.
 */
export async function countTokens(host: string, model: string, text: string): Promise<number> {
  const post = async (body: object) => {
    const r = await fetch(`http://${host}/tokenize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!r.ok) throw new Error(`POST /tokenize: HTTP ${r.status}: ${await r.text()}`);
    return r.json();
  };
  let j = await post({ model, prompt: text, add_special_tokens: false });
  if (typeof j.count !== "number") j = await post({ content: text, add_special: false });
  const n = typeof j.count === "number" ? j.count : Array.isArray(j.tokens) ? j.tokens.length : NaN;
  if (!(n > 0) && text.length > 0) throw new Error(`POST /tokenize: no token count in ${JSON.stringify(j).slice(0, 200)}`);
  return n;
}

export type Grab = (metric: string) => number | null;

/**
 * One /metrics snapshot as a lookup, or null if unreachable. Matches only
 * labelled sample lines (`name{...} value`), which is every vLLM metric.
 * `(?:_total)?` because Prometheus appends _total to counters on exposition
 * (vLLM registers `vllm:diffusion_num_denoising_steps`, serves `..._total`).
 * Histogram parts are addressed by full name: `..._seconds_sum` / `_count`.
 */
export async function scrape(host: string): Promise<Grab | null> {
  let text: string;
  try {
    const r = await fetch(`http://${host}/metrics`);
    text = await r.text();
  } catch {
    return null;
  }
  return (metric: string): number | null => {
    const re = new RegExp(`^${metric.replace(/[:]/g, "\\$&")}(?:_total)?\\{[^}]*}\\s+([0-9.eE+-]+)`, "m");
    const m = text.match(re);
    return m ? parseFloat(m[1]) : null;
  };
}

/**
 * Everything we diff around a single request. Requests are issued strictly
 * sequentially, so a delta belongs to our request UNLESS something else is
 * using the server (OpenClaw, omi, … all point at :8000 on this box). The
 * histogram `_count` deltas detect that: anything other than exactly 1 means
 * the server-side numbers are contaminated and get dropped (see serverDelta).
 */
const SNAP_METRICS = {
  prefillSum: "vllm:request_prefill_time_seconds_sum",
  prefillCount: "vllm:request_prefill_time_seconds_count",
  decodeSum: "vllm:request_decode_time_seconds_sum",
  ttftSum: "vllm:time_to_first_token_seconds_sum",
  promptTokens: "vllm:prompt_tokens",
  cachedTokens: "vllm:prompt_tokens_cached",
  genTokens: "vllm:generation_tokens",
  drafts: "vllm:spec_decode_num_drafts",
  draftTokens: "vllm:spec_decode_num_draft_tokens",
  accepted: "vllm:spec_decode_num_accepted_tokens",
  diffSteps: "vllm:diffusion_num_denoising_steps",
  diffPositions: "vllm:diffusion_num_canvas_positions",
  diffCommitted: "vllm:diffusion_num_committed_tokens",
} as const;

export type Snapshot = { [K in keyof typeof SNAP_METRICS]: number | null };

export async function snapshot(host: string): Promise<Snapshot | null> {
  const grab = await scrape(host);
  if (!grab) return null;
  const out = {} as Snapshot;
  for (const [k, name] of Object.entries(SNAP_METRICS)) out[k as keyof Snapshot] = grab(name);
  return out;
}

export interface ServerDelta {
  /** false when other traffic hit the server during our request. */
  clean: boolean;
  requests: number | null;
  prefillSec: number | null;
  decodeSec: number | null;
  ttftSec: number | null;
  promptTokens: number | null;
  cachedTokens: number | null;
  genTokens: number | null;
  /** MTP / spec decode: 1 + accepted/drafts. Null without spec decode. */
  acceptLen: number | null;
  acceptRate: number | null;
  /** Diffusion: denoising steps per canvas (upstream `vllm bench serve` math). */
  stepsPerCanvas: number | null;
}

export function serverDelta(a: Snapshot | null, b: Snapshot | null): ServerDelta | null {
  if (!a || !b) return null;
  const d = (k: keyof Snapshot) => (a[k] === null || b[k] === null ? null : (b[k] as number) - (a[k] as number));
  const requests = d("prefillCount");
  const clean = requests === 1;
  const keep = (x: number | null) => (clean ? x : null);
  const drafts = d("drafts"), draftTok = d("draftTokens"), acc = d("accepted");
  let stepsPerCanvas: number | null = null;
  const steps = d("diffSteps"), pos = d("diffPositions"), com = d("diffCommitted");
  if (steps && pos && com && steps > 0 && com > 0) {
    const canvasLen = pos / steps;
    const canvases = com / canvasLen;
    const denoise = steps - canvases;
    if (denoise > 0 && canvases > 0) stepsPerCanvas = denoise / canvases;
  }
  return {
    clean,
    requests,
    prefillSec: keep(d("prefillSum")),
    decodeSec: keep(d("decodeSum")),
    ttftSec: keep(d("ttftSum")),
    promptTokens: keep(d("promptTokens")),
    cachedTokens: keep(d("cachedTokens")),
    genTokens: keep(d("genTokens")),
    acceptLen: clean && drafts && drafts > 0 && acc !== null ? 1 + acc / drafts : null,
    acceptRate: clean && draftTok && draftTok > 0 && acc !== null ? acc / draftTok : null,
    stepsPerCanvas: clean ? stepsPerCanvas : null,
  };
}

/**
 * Presence of the diffusion counters IS the detector — no endpoint reports
 * whether a model is a dLLM. Diffusion models 400 on ANY explicit temperature
 * (vLLM `_validate_diffusion`), so callers must omit it for them.
 */
export async function detectDiffusion(host: string): Promise<boolean> {
  const s = await snapshot(host);
  return !!s && s.diffSteps !== null;
}
