/**
 * One streamed /v1/chat/completions call, with per-chunk timing.
 *
 * Reasoning models stream thinking as `reasoning` / `reasoning_content` deltas
 * and may never emit `content`; both are decoded tokens, so TTFT is whichever
 * arrives first. The split between them is kept because "how much did it think
 * before answering" is one of the things we benchmark.
 */
import { countTokens } from "./server.ts";

export interface ChatOpts {
  host: string;
  model: string;
  messages: { role: string; content: string }[];
  maxTokens: number;
  /** Forces a fixed decode length (vLLM extension). Ignored for diffusion. */
  minTokens?: number;
  /** Diffusion models 400 on any explicit temperature: pass false for them. */
  greedy: boolean;
  /** Merged into the request body (e.g. reasoning_effort). */
  extra?: Record<string, unknown>;
}

export interface ChatResult {
  content: string;
  reasoning: string;
  finishReason: string | null;
  promptTokens: number | null;
  completionTokens: number | null;
  /** Tokens of the reasoning text; from usage if the server reports it, else /tokenize. */
  reasoningTokens: number | null;
  /** Seconds from request start to the first decoded text of either kind. */
  ttft: number | null;
  /** Seconds from request start to the first `content` delta (answer start). */
  ttfc: number | null;
  total: number;
  /** Gaps between consecutive text-bearing chunks, seconds. */
  chunkGaps: number[];
  chunks: number;
}

function deltaFields(delta: any): { reasoning: string; content: string } {
  return {
    reasoning: delta?.reasoning || delta?.reasoning_content || "",
    content: delta?.content || "",
  };
}

export async function chat(o: ChatOpts): Promise<ChatResult> {
  const body: Record<string, unknown> = {
    model: o.model,
    messages: o.messages,
    max_tokens: o.maxTokens,
    stream: true,
    stream_options: { include_usage: true },
    ...o.extra,
  };
  if (o.greedy) {
    body.temperature = 0.0;
    if (o.minTokens) body.min_tokens = o.minTokens;
  }

  const t0 = performance.now();
  const resp = await fetch(`http://${o.host}/v1/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status}: ${(await resp.text()).slice(0, 500)}`);

  let content = "", reasoning = "";
  let ttft: number | null = null, ttfc: number | null = null;
  let last: number | null = null;
  const chunkGaps: number[] = [];
  let chunks = 0;
  let finishReason: string | null = null;
  let usage: any = null;

  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let nl: number;
    while ((nl = buf.indexOf("\n")) !== -1) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith("data:")) continue;
      const payload = line.slice(5).trim();
      if (payload === "[DONE]") continue;
      const chunk = JSON.parse(payload);
      const choice = chunk.choices?.[0];
      const f = deltaFields(choice?.delta);
      if (f.reasoning || f.content) {
        const now = (performance.now() - t0) / 1000;
        if (ttft === null) ttft = now;
        if (f.content && ttfc === null) ttfc = now;
        if (last !== null) chunkGaps.push(now - last);
        last = now;
        chunks++;
        reasoning += f.reasoning;
        content += f.content;
      }
      if (choice?.finish_reason) finishReason = choice.finish_reason;
      if (chunk.usage) usage = chunk.usage;
    }
  }
  const total = (performance.now() - t0) / 1000;

  let reasoningTokens: number | null = usage?.completion_tokens_details?.reasoning_tokens ?? null;
  if (reasoningTokens === null) {
    // Counted after timing stops, so the extra request costs nothing measured.
    reasoningTokens = reasoning ? await countTokens(o.host, o.model, reasoning).catch(() => null) : 0;
  }
  return {
    content,
    reasoning,
    finishReason,
    promptTokens: usage?.prompt_tokens ?? null,
    completionTokens: usage?.completion_tokens ?? null,
    reasoningTokens,
    ttft,
    ttfc,
    total,
    chunkGaps,
    chunks,
  };
}
