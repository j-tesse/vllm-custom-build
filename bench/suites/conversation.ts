/**
 * Conversational examples: replay a fixed conversation and record what the
 * model says next. For reading side by side across models: tone when corrected,
 * medical questions, structuring thoughts, and so on.
 *
 * Deliberately unscored (`score` is null). Tone doesn't reduce to a regex, and
 * the only judge that fits on this box is the model under test. `ok` only means
 * that a complete, non-empty reply came back.
 *
 * One case = one file, cases/conversation/<id>.md; new cases need no code:
 *
 *   title: Short name
 *   probes: What to look for in the reply. For the reader, never sent to the model.
 *   ---
 *   User: first message, may span lines and contain blank lines or code
 *
 *   Agent: scripted reply; plant the mistake here
 *
 *   User: the message the model has to answer
 *
 * A turn starts at a line beginning with `User:`, `Agent:` or `System:` (exact
 * case). The last turn must be the user's. The messages are stored with each
 * result, so old replies stay readable after a case is edited.
 */
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chat } from "../lib/chat.ts";
import type { Metrics, ScenarioResult } from "../lib/record.ts";
import { medianOf } from "../lib/stats.ts";
import { matches, type Suite } from "./types.ts";

const CASES_DIR = join(dirname(fileURLToPath(import.meta.url)), "..", "cases", "conversation");
const ROLES: Record<string, string> = { User: "user", Agent: "assistant", System: "system" };

export interface Message { role: string; content: string }
export interface Conversation { id: string; title: string; probes: string; messages: Message[] }
/** ScenarioResult.details of this suite; report.ts reads it back. */
export interface ConversationDetails {
  title: string;
  probes: string;
  messages: Message[];
  answer: string;
  reasoning: string;
  finishReason: string | null;
}

/** Throws on a malformed case, so a typo can't silently change what the model is asked. */
export function parseConversation(id: string, text: string): Conversation {
  const fail = (why: string): never => { throw new Error(`conversation/${id}: ${why}`); };
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const sep = lines.indexOf("---");
  if (sep < 0) fail("no `---` line between header and conversation");
  const head: Record<string, string> = {};
  for (const l of lines.slice(0, sep)) {
    if (!l.trim()) continue;
    const m = l.match(/^(title|probes):\s*(\S.*)$/);
    if (!m) fail(`bad header line: ${l}`);
    else head[m[1]] = m[2].trim();
  }
  if (!head.title || !head.probes) fail("header needs `title:` and `probes:`");

  const messages: Message[] = [];
  for (const l of lines.slice(sep + 1)) {
    const m = l.match(/^(User|Agent|System):(?:\s(.*))?$/);
    if (m) messages.push({ role: ROLES[m[1]], content: m[2] ?? "" });
    else if (messages.length) messages.at(-1)!.content += `\n${l}`;
    else if (l.trim()) fail(`text before the first turn: ${l}`);
  }
  for (const m of messages) m.content = m.content.trim();
  if (messages.some((m) => !m.content)) fail("empty turn");
  // Chat templates (Gemma's among them) reject turns that don't alternate.
  const turns = messages[0]?.role === "system" ? messages.slice(1) : messages;
  if (!turns.length || turns.some((m, i) => m.role !== (i % 2 ? "assistant" : "user")))
    fail("turns must alternate User/Agent, starting with User (after an optional System)");
  if (turns.at(-1)!.role !== "user") fail("last turn must be User");
  return { id, title: head.title, probes: head.probes, messages };
}

export function conversationIds(): string[] {
  return readdirSync(CASES_DIR).filter((f) => f.endsWith(".md")).map((f) => f.slice(0, -3)).sort();
}

export function loadConversation(id: string): Conversation {
  return parseConversation(id, readFileSync(join(CASES_DIR, `${id}.md`), "utf8"));
}

/**
 * Completion tokens that weren't reasoning. A subtraction, so the two add up to
 * completionTokens; it includes the few control tokens around the reply. Also
 * derives the count for runs saved before the metric was stored.
 */
export function responseTokens(m: Metrics): number | null {
  if (m.responseTokens != null) return m.responseTokens;
  return m.completionTokens == null || m.reasoningTokens == null ? null : Math.max(0, m.completionTokens - m.reasoningTokens);
}

export const indent = (s: string, pad = "    ") => s.split("\n").map((l) => (l ? pad + l : l)).join("\n");

export const conversation: Suite = {
  name: "conversation",
  defaultEffort: "medium",

  async run(ctx) {
    const reps = ctx.args.reps > 0 ? ctx.args.reps : 1;
    const out: ScenarioResult[] = [];
    for (const id of conversationIds().filter((x) => matches(ctx.args.filter, x)))
      for (let rep = 0; rep < reps; rep++) {
        const base: ScenarioResult = { suite: "conversation", scenario: id, rep, ok: null, score: null, metrics: {} };
        try {
          const c = loadConversation(id);
          const r = await chat({
            host: ctx.host, model: ctx.model, greedy: !ctx.isDiffusion, maxTokens: 8192, messages: c.messages,
            extra: ctx.effort ? { reasoning_effort: ctx.effort } : undefined,
          });
          const answer = r.content.trim();
          const words = answer ? answer.split(/\s+/).length : 0;
          const details: ConversationDetails = {
            title: c.title, probes: c.probes, messages: c.messages, answer, reasoning: r.reasoning, finishReason: r.finishReason,
          };
          const replyTokens = responseTokens({ completionTokens: r.completionTokens, reasoningTokens: r.reasoningTokens });
          out.push({
            ...base, ok: !!answer && r.finishReason !== "length", details,
            metrics: {
              words, reasoningTokens: r.reasoningTokens, responseTokens: replyTokens, completionTokens: r.completionTokens,
              ttfc: r.ttfc, wallSec: r.total,
            },
          });
          ctx.log(
            `\n  ${id}  rep ${rep}  ${words} words  ${r.reasoningTokens ?? "?"} reasoning + ${replyTokens ?? "?"} response tok  ${r.total.toFixed(1)}s` +
            (r.finishReason === "length" ? "  (TRUNCATED at max_tokens)" : "") + `\n${indent(answer || "(empty reply)")}`,
          );
        } catch (e) {
          out.push({ ...base, ok: false, error: (e as Error).message });
          ctx.log(`  ${id}  ERROR: ${(e as Error).message}`);
        }
      }
    return out;
  },

  summarize(results) {
    const ok = results.filter((r) => !r.error);
    return {
      replies: ok.filter((r) => r.ok).length,
      words: medianOf(ok, (r) => r.metrics.words),
      reasoningTokens: medianOf(ok, (r) => r.metrics.reasoningTokens),
      responseTokens: medianOf(ok, (r) => responseTokens(r.metrics)),
      wallSec: medianOf(ok, (r) => r.metrics.wallSec),
    };
  },
};
