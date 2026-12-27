/**
 * Which reasoning_effort levels does the served model really have?
 *
 * vLLM has no endpoint for this: the enum in its API schema is the same for
 * every model, and what a level does is up to the chat template. So render one
 * prompt per level, without generating anything, and compare. Levels that render
 * the same prompt ARE the same to the model; a 400 means the template rejects it.
 * This shows which levels differ, not how much more the model thinks.
 *
 * Rendering: vLLM /tokenize with `messages`; llama.cpp /apply-template (its
 * /tokenize ignores `messages` and returns no tokens).
 */
import type { ReasoningLevels } from "./record.ts";

export const DEFAULT = "default";
export const LEVELS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/** Rendered prompt as a comparable string; null = the template rejected this level. */
export type Render = (level: string) => Promise<string | null>;

/** Groups levels by rendered prompt, the server's default first. Null when even the default doesn't render. */
export async function groupLevels(render: Render): Promise<ReasoningLevels | null> {
  const byPrompt = new Map<string, string[]>();
  const unsupported: string[] = [];
  for (const level of [DEFAULT, ...LEVELS]) {
    const p = await render(level);
    if (p === null) {
      if (level === DEFAULT) return null;
      unsupported.push(level);
    } else byPrompt.set(p, [...(byPrompt.get(p) ?? []), level]);
  }
  return { groups: [...byPrompt.values()], unsupported };
}

/** Null when the server offers no way to render a prompt: unknown, not "no levels". */
export async function probeLevels(host: string, model: string): Promise<ReasoningLevels | null> {
  const messages = [{ role: "user", content: "hi" }];
  const post = async (path: string, body: object): Promise<any> => {
    const r = await fetch(`http://${host}${path}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    if (r.status === 400) return null;
    if (!r.ok) throw new Error(`POST ${path}: HTTP ${r.status}`);
    return r.json();
  };
  const vllm: Render = async (level) => {
    // b29 ignores a top-level reasoning_effort on /tokenize, so also pass the kwargs
    // the chat endpoint derives from it. Newer builds use the top-level one, which
    // applies --reasoning-effort-map as chat does.
    const j = await post("/tokenize", { model, messages, ...(level === DEFAULT ? {} : {
      reasoning_effort: level, chat_template_kwargs: { reasoning_effort: level, enable_thinking: level !== "none" },
    }) });
    if (j === null) return null;
    if (!j.tokens?.length) throw new Error("POST /tokenize: messages not rendered");
    return JSON.stringify(j.tokens);
  };
  const llamaCpp: Render = async (level) => {
    const j = await post("/apply-template", { messages, ...(level === DEFAULT ? {} : { reasoning_effort: level }) });
    if (j === null) return null;
    if (typeof j.prompt !== "string") throw new Error("POST /apply-template: no prompt");
    return j.prompt;
  };
  for (const render of [vllm, llamaCpp]) {
    const got = await groupLevels(render).catch(() => null);
    if (got) return got;
  }
  return null;
}

export function describeLevels(l: ReasoningLevels | null): string {
  if (!l) return "unknown (server can't render prompts)";
  return l.groups.map((g) => g.join("=")).join(" | ") + (l.unsupported.length ? `  rejected: ${l.unsupported.join(", ")}` : "");
}

/**
 * The effort a suite sends; "" = send none. An explicit --thinking always wins,
 * even if the model rejects it: the user asked. A suite's own default is dropped
 * instead, so a model without that level still gets benchmarked.
 */
export function resolveEffort(asked: string | null, suiteDefault: string | undefined, levels: ReasoningLevels | null): string {
  if (asked !== null) return asked === DEFAULT ? "" : asked;
  return suiteDefault && !levels?.unsupported.includes(suiteDefault) ? suiteDefault : "";
}
