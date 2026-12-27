/**
 * Code review: find the bugs planted in a plausible diff. Mechanical scoring,
 * no judge. The answer is a location plus a reason, so a regex rubric over
 * prose (as in smartness) is unnecessary.
 *
 * One case = one directory under cases/review/:
 *   diff.patch   unified diff shown to the model verbatim
 *   case.json    bugs[] {id, file, line, match, issue?, explanation}
 *                decoys[] {file, line, match, note}: correct changes that look
 *                risky. Never scored directly; FPs near them are counted so
 *                "fell for the decoy" is visible.
 * `line` is the NEW-file line number and `match` a substring of that line.
 * --selftest re-derives each line from diff.patch, so a hand-edited diff can't
 * silently shift metadata. Author cases as real before/after files and generate
 * the diff with `git diff`. Never hand-write hunks.
 *
 * Scoring: the model replies with JSON [{file, line, issue}]. A finding hits a
 * bug if its file matches (suffix match, a/ b/ stripped), |line - bug.line| <=
 * LINE_TOL, and the bug's optional `issue` regex matches the finding's text.
 * Matching is one-to-one, nearest first. A second finding on an already-matched
 * bug is a false positive ("dup"). Otherwise "flag every line" would collect
 * the lines around each bug as free hits.
 *   recall = bugs hit / bugs; precision = hits / findings; score = F1.
 * Unparseable output scores 0 (details.error). `[]` is valid and scores 0.
 */
import { readdirSync, readFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chat } from "../lib/chat.ts";
import type { Metrics, ScenarioResult } from "../lib/record.ts";
import { mean, medianOf } from "../lib/stats.ts";
import { matches, type Suite } from "./types.ts";

const CASES_DIR = join(dirname(fileURLToPath(import.meta.url)), "..", "cases", "review");

/**
 * Models count new-file lines from the @@ header by hand and miss by a few:
 * Inkling 2 Mini (medium effort) put a correctly explained bug 3 lines low,
 * with a systematic -3 on every finding in that answer. ±3 absorbs that. The
 * issue regex, not the tolerance, guards against "right place, wrong reason".
 */
export const LINE_TOL = 3;

/**
 * Above smartness's 8192: at default effort Inkling 2 Mini spends 10k+ tokens
 * on the medium case. On the ~450-line case it re-verifies or loops past even
 * 64k, yet at reasoning_effort=low it answers 3/3 in ~5k (2026-12-14). A
 * truncation is therefore an overthinking failure, not a budget problem.
 */
const REVIEW_MAX_TOKENS = 16384;

interface Planted { file: string; line: number; match: string }
export interface Bug extends Planted { id: string; issue?: string; explanation: string }
export interface Decoy extends Planted { note: string }
export interface ReviewCase { id: string; diff: string; bugs: Bug[]; decoys: Decoy[] }
export interface Finding { file: string; line: number; issue: string }

export function loadReviewCases(): ReviewCase[] {
  if (!existsSync(CASES_DIR)) return [];
  return readdirSync(CASES_DIR, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => {
      const dir = join(CASES_DIR, d.name);
      const c = JSON.parse(readFileSync(join(dir, "case.json"), "utf8"));
      return { id: d.name, diff: readFileSync(join(dir, "diff.patch"), "utf8"), bugs: c.bugs, decoys: c.decoys ?? [] };
    });
}

export const TASK =
  "You are reviewing the git diff below before it is merged. Find the bugs this change introduces: code " +
  "that is now incorrect (wrong results, crashes, data loss, resource leaks, broken error handling). Do NOT " +
  "report style, naming, performance, missing tests, or speculative concerns. Every finding that is not a " +
  "real bug counts against you, so report only issues you are confident are wrong.\n\n" +
  "Reply with a JSON array in a ```json fenced block, one object per bug:\n" +
  '```json\n[{"file": "path/as/in/diff.ext", "line": 42, "issue": "one sentence: what is wrong and its effect"}]\n```\n' +
  "`file` is the path on the new (+++ b/) side without the b/ prefix. `line` is the line number in the NEW " +
  "version of the file (count from the @@ hunk header's +start). Reply with [] if there are no bugs.";

/** New-file line number → {text, added} for every line visible in the diff, per file. */
export function newSideLines(diff: string): Map<string, Map<number, { text: string; added: boolean }>> {
  const out = new Map<string, Map<number, { text: string; added: boolean }>>();
  let cur: Map<number, { text: string; added: boolean }> | null = null;
  let n = 0;
  for (const l of diff.split("\n")) {
    if (l.startsWith("+++ ")) {
      const p = l.slice(4).trim();
      cur = p === "/dev/null" ? null : new Map();
      if (cur) out.set(p.replace(/^b\//, ""), cur);
      continue;
    }
    if (l.startsWith("--- ") || l.startsWith("diff ") || l.startsWith("index ")) continue;
    const h = l.match(/^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@/);
    if (h) { n = parseInt(h[1], 10); continue; }
    if (!cur) continue;
    if (l.startsWith("+")) cur.set(n++, { text: l.slice(1), added: true });
    else if (l.startsWith(" ")) cur.set(n++, { text: l.slice(1), added: false });
    else if (l === "") cur.set(n++, { text: "", added: false }); // context blank line with stripped trailing space
    // "-" and "\ No newline" lines don't exist on the new side.
  }
  return out;
}

/** Selftest: every bug/decoy line must exist on the new side, be an added line, and contain `match`. */
export function verifyCase(c: ReviewCase): string[] {
  const lines = newSideLines(c.diff);
  const problems: string[] = [];
  for (const p of [...c.bugs.map((b) => ({ ...b, kind: `bug ${b.id}` })), ...c.decoys.map((d) => ({ ...d, kind: "decoy" }))]) {
    const l = lines.get(p.file)?.get(p.line);
    if (!lines.has(p.file)) problems.push(`${p.kind}: ${p.file} not in diff`);
    else if (!l) problems.push(`${p.kind}: ${p.file}:${p.line} not visible in diff`);
    else if (!l.added) problems.push(`${p.kind}: ${p.file}:${p.line} is a context line, not added`);
    else if (!l.text.includes(p.match)) problems.push(`${p.kind}: ${p.file}:${p.line} is ${JSON.stringify(l.text.trim())}`);
  }
  for (const b of c.bugs) if (b.issue && !new RegExp(b.issue, "i").test(b.explanation))
    problems.push(`bug ${b.id}: its own explanation fails its issue regex`);
  return problems;
}

/** Fenced block (last one that parses wins), else first '[' to last ']'. Accepts {findings: [...]}. */
export function parseFindings(answer: string): { findings: Finding[] } | { error: string } {
  const candidates = [...answer.matchAll(/```[a-z]*\s*\n([\s\S]*?)```/gi)].map((m) => m[1]).reverse();
  const a = answer.indexOf("["), b = answer.lastIndexOf("]");
  if (a !== -1 && b > a) candidates.push(answer.slice(a, b + 1));
  for (const text of candidates) {
    let v: unknown;
    try { v = JSON.parse(text.trim()); } catch { continue; }
    if (v && !Array.isArray(v) && Array.isArray((v as any).findings)) v = (v as any).findings;
    if (!Array.isArray(v)) continue;
    // Malformed entries are kept with line NaN: they can't hit, so they count as FPs.
    return {
      findings: v.map((f: any) => ({
        file: String(f?.file ?? ""),
        line: typeof f?.line === "number" ? f.line : parseInt(String(f?.line ?? ""), 10),
        issue: String(f?.issue ?? f?.description ?? ""),
      })),
    };
  }
  return { error: answer.trim() ? "no parseable JSON array in answer" : "empty answer" };
}

const norm = (p: string) => p.trim().replace(/^\.?\//, "").replace(/^[ab]\//, "");
const sameFile = (a: string, b: string) => {
  const x = norm(a), y = norm(b);
  return !!x && (x === y || x.endsWith("/" + y) || y.endsWith("/" + x));
};

export type Verdict = "hit" | "dup" | "wrong-reason" | "fp";
export interface MatchDetail extends Finding { verdict: Verdict; bug?: string; dist?: number; decoy?: string }
export interface ReviewScore {
  recall: number;
  precision: number | null;
  f1: number;
  found: string[];
  missed: string[];
  falsePositives: number;
  decoyHits: number;
  matches: MatchDetail[];
}

export function scoreFindings(c: ReviewCase, findings: Finding[], tol = LINE_TOL): ReviewScore {
  const near = (f: Finding, p: Planted) => sameFile(f.file, p.file) && Math.abs(f.line - p.line) <= tol;
  const reasonOk = (f: Finding, b: Bug) => !b.issue || new RegExp(b.issue, "i").test(f.issue);
  // All eligible pairs, nearest first → greedy one-to-one assignment.
  const pairs = findings.flatMap((f, fi) => c.bugs.flatMap((b, bi) =>
    near(f, b) && reasonOk(f, b) ? [{ fi, bi, d: Math.abs(f.line - b.line) }] : []));
  pairs.sort((x, y) => x.d - y.d || x.fi - y.fi);
  const fTaken = new Map<number, { bi: number; d: number }>(), bTaken = new Set<number>();
  for (const p of pairs) {
    if (fTaken.has(p.fi) || bTaken.has(p.bi)) continue;
    fTaken.set(p.fi, p); bTaken.add(p.bi);
  }
  const details: MatchDetail[] = findings.map((f, fi) => {
    const m = fTaken.get(fi);
    if (m) return { ...f, verdict: "hit", bug: c.bugs[m.bi].id, dist: m.d };
    const decoy = c.decoys.find((d) => near(f, d));
    const extra = decoy ? { decoy: decoy.match.trim() } : {};
    const dupOf = c.bugs.find((b) => near(f, b) && reasonOk(f, b));
    if (dupOf) return { ...f, ...extra, verdict: "dup", bug: dupOf.id };
    const placed = c.bugs.find((b) => near(f, b));
    if (placed) return { ...f, ...extra, verdict: "wrong-reason", bug: placed.id };
    return { ...f, ...extra, verdict: "fp" };
  });
  const hits = fTaken.size;
  const recall = hits / c.bugs.length;
  const precision = findings.length ? hits / findings.length : null;
  const f1 = precision && recall ? (2 * precision * recall) / (precision + recall) : 0;
  return {
    recall, precision, f1,
    found: c.bugs.filter((_, i) => bTaken.has(i)).map((b) => b.id),
    missed: c.bugs.filter((_, i) => !bTaken.has(i)).map((b) => b.id),
    falsePositives: findings.length - hits,
    decoyHits: details.filter((d) => d.verdict !== "hit" && d.decoy).length,
    matches: details,
  };
}

/** Selftest helpers: the ideal answer, and one that flags every added line. */
export function perfectAnswer(c: ReviewCase, offset = 0): string {
  return "```json\n" + JSON.stringify(c.bugs.map((b) => ({ file: b.file, line: b.line + offset, issue: b.explanation }))) + "\n```";
}
export function flagEverythingAnswer(c: ReviewCase): string {
  // Issue text satisfies every regex, so only precision can drop.
  const issue = c.bugs.map((b) => b.explanation).join(" ");
  const all = [...newSideLines(c.diff)].flatMap(([file, ls]) =>
    [...ls].filter(([, l]) => l.added && l.text.trim()).map(([line]) => ({ file, line, issue })));
  return JSON.stringify(all);
}

export const review: Suite = {
  name: "review",
  // Not medium like the others: Inkling 2 Mini overthinks the hard C case into
  // truncation at its own default, and the saved history is at low.
  defaultEffort: "low",

  async run(ctx) {
    const reps = ctx.args.reps > 0 ? ctx.args.reps : 1;
    const cases = loadReviewCases().filter((c) => matches(ctx.args.filter, c.id));
    const out: ScenarioResult[] = [];
    for (const c of cases)
      for (let rep = 0; rep < reps; rep++) {
        const base: ScenarioResult = { suite: "review", scenario: c.id, rep, ok: null, score: null, metrics: {} };
        try {
          const r = await chat({
            host: ctx.host, model: ctx.model, greedy: !ctx.isDiffusion, maxTokens: REVIEW_MAX_TOKENS,
            extra: ctx.effort ? { reasoning_effort: ctx.effort } : undefined,
            messages: [{ role: "user", content: `${TASK}\n\n${c.diff}` }],
          });
          const parsed = parseFindings(r.content);
          const s = "findings" in parsed ? scoreFindings(c, parsed.findings) : null;
          const m: Metrics = {
            score: s?.f1 ?? 0,
            recall: s?.recall ?? 0,
            precision: s?.precision ?? null,
            findings: s ? s.matches.length : null,
            falsePositives: s?.falsePositives ?? null,
            decoyHits: s?.decoyHits ?? null,
            bugs: c.bugs.length,
            reasoningTokens: r.reasoningTokens,
            completionTokens: r.completionTokens,
            wallSec: r.total,
          };
          const details = {
            answer: r.content, reasoning: r.reasoning, finishReason: r.finishReason,
            ...("error" in parsed ? { error: parsed.error } : { found: s!.found, missed: s!.missed, matches: s!.matches }),
          };
          out.push({ ...base, score: m.score, ok: !!s && r.finishReason !== "length", metrics: m, details });
          ctx.log(
            `  ${c.id.padEnd(22)} rep ${rep}  F1 ${(m.score as number).toFixed(2)}  ` +
            (s ? `found ${s.found.length}/${c.bugs.length}  ${s.falsePositives} FP${s.decoyHits ? ` (${s.decoyHits} on decoys)` : ""}`
               : `UNPARSEABLE: ${(parsed as { error: string }).error}`) +
            `  ${r.reasoningTokens ?? "?"} reasoning tok  ${r.total.toFixed(1)}s` +
            (s?.missed.length ? `\n    missed: ${s.missed.join(", ")}` : "") +
            (s ? s.matches.filter((x) => x.verdict !== "hit").map((x) =>
              `\n    ${x.verdict}: ${x.file}:${x.line}${x.bug ? ` [${x.bug}]` : ""}${x.decoy ? " [decoy]" : ""}  ${x.issue.slice(0, 100)}`).join("") : "") +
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
    return {
      score: mean(ok.map((r) => r.metrics.score as number)),
      recall: mean(ok.map((r) => r.metrics.recall as number)),
      precision: mean(ok.map((r) => r.metrics.precision).filter((x): x is number => x != null)),
      findings: medianOf(ok, (r) => r.metrics.findings),
      reasoningTokens: medianOf(ok, (r) => r.metrics.reasoningTokens),
      wallSec: medianOf(ok, (r) => r.metrics.wallSec),
    };
  },
};
