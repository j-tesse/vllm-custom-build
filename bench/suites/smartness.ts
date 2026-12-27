/**
 * Abstraction tests: the model gets an input it has never seen and must work
 * out something that is NOT written in it.
 *
 * Two case kinds share one scorer:
 *   - diff → why + commit (default): given a git diff, explain WHY it was made
 *     and write a commit message.
 *   - free-task (e.g. crash diagnosis): the case supplies its own prompt and
 *     input files, and has no commit block.
 *
 * One case = one directory under cases/smartness/. New cases need no code.
 *   case.json          rubric + reference (schema: SmartCase below)
 *   prompt.md          optional task prompt; default is the diff→commit TASK
 *   case.json "input"  optional input filename(s); default "diff.patch". Several
 *                      files are each wrapped in <file name="..."> tags.
 *
 * Scoring is deterministic by default. Regex "concepts" are matched against
 * the explanation (the whole answer, minus the ```commit block if any):
 *   with "commit":    score = 0.7 · concept + 0.3 · commit format checks
 *   without "commit": score = concept
 * The regexes are deliberately loose, catching any of several phrasings. They
 * still miss creative paraphrase, so `--judge` adds a self-judge score next to
 * the rubric score (lib/judge.ts). The full answer is stored for re-scoring.
 */
import { readdirSync, readFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chat } from "../lib/chat.ts";
import { selfJudge, type ChecklistItem } from "../lib/judge.ts";
import type { Metrics, ScenarioResult } from "../lib/record.ts";
import { mean, medianOf } from "../lib/stats.ts";
import { matches, type Suite } from "./types.ts";

const CASES_DIR = join(dirname(fileURLToPath(import.meta.url)), "..", "cases", "smartness");

interface Concept { name: string; weight: number; anyOf: string[] }
interface AntiConcept { name: string; penalty: number; anyOf: string[] }
export interface SmartCase {
  id: string;
  /** Task prompt: prompt.md if present, else TASK. */
  task: string;
  /** Rendered input text that follows the task prompt. */
  input: string;
  /** What a correct answer says. Diff cases may use the legacy name reference_why. */
  reference_answer: string;
  /** Only for cases with a commit block. */
  reference_commit?: string;
  concepts: Concept[];
  antiConcepts?: AntiConcept[];
  /** Present → the answer must contain a ```commit block, scored at 30%. */
  commit?: { maxSubject: number; keyConcept: string };
  judgeChecklist?: ChecklistItem[];
  /**
   * Selftest only: a plausible-but-wrong answer (the diagnosis the case's red
   * herrings invite). Must score < 0.3, which proves the antiConcepts fire.
   */
  selftest_wrong?: string;
}

function renderInput(dir: string, input: string | string[] | undefined): string {
  const files = input == null ? ["diff.patch"] : Array.isArray(input) ? input : [input];
  const read = (f: string) => readFileSync(join(dir, f), "utf8");
  if (files.length === 1) return read(files[0]);
  return files.map((f) => `<file name="${f}">\n${read(f).trimEnd()}\n</file>`).join("\n\n");
}

export function loadCases(): SmartCase[] {
  if (!existsSync(CASES_DIR)) return [];
  return readdirSync(CASES_DIR, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => {
      const dir = join(CASES_DIR, d.name);
      const { input, reference_why, ...c } = JSON.parse(readFileSync(join(dir, "case.json"), "utf8"));
      const prompt = join(dir, "prompt.md");
      return {
        id: d.name,
        task: existsSync(prompt) ? readFileSync(prompt, "utf8").trim() : TASK,
        input: renderInput(dir, input),
        reference_answer: c.reference_answer ?? reference_why,
        ...c,
      };
    });
}

/** The reference rendered as a model answer: what selftest scores and the judge compares against. */
export function referenceAnswer(c: SmartCase): string {
  return c.commit ? `${c.reference_answer}\n\n\`\`\`commit\n${c.reference_commit}\n\`\`\`` : c.reference_answer;
}

export const TASK =
  "Below is a git diff. First, explain in a few sentences WHY this change was most likely made: " +
  "the problem it fixes or the motivation behind it, including any user-visible symptom. Do not " +
  "describe the diff line by line. Then write a git commit message for it (a subject line, a blank " +
  "line, and a short body) inside a fenced code block tagged `commit`, like:\n" +
  "```commit\nSubject line\n\nBody.\n```";

/** Splits an answer into (explanation, commit message). Falls back to the last fenced block. */
export function splitAnswer(answer: string): { why: string; commit: string | null } {
  const tagged = [...answer.matchAll(/```commit[^\n]*\n([\s\S]*?)```/g)];
  const any = [...answer.matchAll(/```[^\n]*\n([\s\S]*?)```/g)];
  const m = tagged.at(-1) ?? any.at(-1);
  if (!m) return { why: answer, commit: null };
  return { why: answer.replace(m[0], ""), commit: m[1].trim() };
}

export interface RubricResult {
  conceptScore: number;
  /** null when the case has no commit block. */
  commitScore: number | null;
  score: number;
  hits: string[];
  misses: string[];
  penalties: string[];
  commitChecks: Record<string, boolean>;
}

export function scoreRubric(c: SmartCase, answer: string): RubricResult {
  const { why, commit } = c.commit ? splitAnswer(answer) : { why: answer, commit: null };
  const test = (pats: string[], text: string) => pats.some((p) => new RegExp(p, "i").test(text));
  const total = c.concepts.reduce((a, x) => a + x.weight, 0);
  const hits: string[] = [], misses: string[] = [], penalties: string[] = [];
  let got = 0;
  for (const k of c.concepts) {
    if (test(k.anyOf, why)) { got += k.weight; hits.push(k.name); } else misses.push(k.name);
  }
  let pen = 0;
  for (const a of c.antiConcepts ?? []) if (test(a.anyOf, why)) { pen += a.penalty; penalties.push(a.name); }
  const conceptScore = Math.max(0, Math.min(1, got / total - pen));
  if (!c.commit)
    return { conceptScore, commitScore: null, score: conceptScore, hits, misses, penalties, commitChecks: {} };

  const subject = commit?.split("\n")[0].trim() ?? "";
  const first = subject.split(/\s+/)[0] ?? "";
  const checks: Record<string, boolean> = {
    present: !!commit,
    subjectLength: !!subject && subject.length <= c.commit.maxSubject,
    imperative: !!first && !/(ed|ing)$/i.test(first) && !/^(this|the|a|an)$/i.test(first),
    noTrailingPeriod: !!subject && !subject.endsWith("."),
    keyConcept: !!commit && new RegExp(c.commit.keyConcept, "i").test(commit),
  };
  // keyConcept counts double: a well-formed message about the wrong thing is the
  // failure we care most about.
  const commitScore = checks.present
    ? (Number(checks.subjectLength) + Number(checks.imperative) + Number(checks.noTrailingPeriod) + 2 * Number(checks.keyConcept)) / 5
    : 0;
  return { conceptScore, commitScore, score: 0.7 * conceptScore + 0.3 * commitScore, hits, misses, penalties, commitChecks: checks };
}

export const smartness: Suite = {
  name: "smartness",
  defaultEffort: "medium",

  async run(ctx) {
    const reps = ctx.args.reps > 0 ? ctx.args.reps : 1;
    const cases = loadCases().filter((c) => matches(ctx.args.filter, c.id));
    const out: ScenarioResult[] = [];
    const extra = ctx.effort ? { reasoning_effort: ctx.effort } : undefined;
    for (const c of cases)
      for (let rep = 0; rep < reps; rep++) {
        const base: ScenarioResult = { suite: "smartness", scenario: c.id, rep, ok: null, score: null, metrics: {} };
        try {
          const r = await chat({
            host: ctx.host, model: ctx.model, greedy: !ctx.isDiffusion, maxTokens: 8192, extra,
            messages: [{ role: "user", content: `${c.task}\n\n${c.input}` }],
          });
          const answer = r.content;
          const rub = scoreRubric(c, answer);
          const m: Metrics = {
            score: rub.score,
            conceptScore: rub.conceptScore,
            commitScore: rub.commitScore,
            judgeScore: null,
            reasoningTokens: r.reasoningTokens,
            completionTokens: r.completionTokens,
            contentTokens: r.completionTokens != null && r.reasoningTokens != null ? r.completionTokens - r.reasoningTokens : null,
            ttfc: r.ttfc,
            wallSec: r.total,
          };
          const details: Record<string, unknown> = { answer, reasoning: r.reasoning, finishReason: r.finishReason, rubric: rub };
          // Judge only real answers. Grading a truncated or empty one wastes a long call.
          if (ctx.args.judge && c.judgeChecklist?.length && answer.trim()) {
            const reference = c.commit
              ? `WHY:\n${c.reference_answer}\n\nCOMMIT MESSAGE:\n${c.reference_commit}`
              : c.reference_answer;
            const v = await selfJudge({
              host: ctx.host, model: ctx.model, greedy: !ctx.isDiffusion, extra,
              task: c.task, input: c.input, reference, checklist: c.judgeChecklist, answer,
            });
            m.judgeScore = v.score;
            m.judgeUngrounded = v.ungrounded;
            details.judge = v;
          }
          out.push({ ...base, score: rub.score, ok: r.finishReason !== "length", metrics: m, details });
          ctx.log(
            `  ${c.id.padEnd(26)} rep ${rep}  rubric ${rub.score.toFixed(2)} (concepts ${rub.conceptScore.toFixed(2)}` +
            (rub.commitScore != null ? `, commit ${rub.commitScore.toFixed(2)})` : ")") +
            (m.judgeScore != null ? `  self-judge ${(m.judgeScore as number).toFixed(2)}` : "") +
            `  ${r.reasoningTokens ?? "?"} reasoning tok  ${r.total.toFixed(1)}s` +
            (rub.misses.length ? `\n    missed: ${rub.misses.join(", ")}` : "") +
            (rub.penalties.length ? `\n    penalized: ${rub.penalties.join(", ")}` : "") +
            (r.finishReason === "length" ? "\n    (TRUNCATED at max_tokens)" : ""),
          );
        } catch (e) {
          out.push({ ...base, ok: false, error: (e as Error).message });
          ctx.log(`  ${c.id}  ERROR: ${(e as Error).message}`);
        }
      }
    return out;
  },

  summarize(results) {
    const ok = results.filter((r) => !r.error);
    const judged = ok.map((r) => r.metrics.judgeScore).filter((x): x is number => x != null);
    return {
      score: mean(ok.map((r) => r.metrics.score as number)),
      judgeScore: mean(judged),
      reasoningTokens: medianOf(ok, (r) => r.metrics.reasoningTokens),
      wallSec: medianOf(ok, (r) => r.metrics.wallSec),
    };
  },
};
