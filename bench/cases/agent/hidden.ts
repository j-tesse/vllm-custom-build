/**
 * Factory for "fix a bug, validated by hidden tests" tasks.
 *
 * The fixture is a small multi-file project whose ONE visible test fails in a
 * caller while the root cause sits in a shared helper. After pi finishes,
 * validate() writes hidden tests (never shown to the model) that reach the same
 * helper through other callers and edge cases. A symptom-level patch in the
 * caller passes the visible test and fails hidden ones, so hiddenPassed /
 * hiddenTotal measures understanding rather than test-chasing.
 *
 * Hidden tests run from their own mkdtemp dir (outside the fixture) and load
 * the project by absolute path, substituted for the __PROJECT__ placeholder as
 * a JSON string literal (valid in both JS and Python).
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, mkdirSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, matchesGlob } from "node:path";
import type { AgentTask, Trace } from "../../suites/agent.ts";
import { bashCalls, bashText, call, check, isGitRepo, read, sha } from "./lib.ts";

/** [file, exact old text, new text]; the old text must occur exactly once. */
export type Patch = [file: string, from: string, to: string][];

export interface HiddenTaskSpec {
  id: string;
  lang: "node" | "python";
  /** Fixture: relative path → content. Directories are created as needed. */
  files: Record<string, string>;
  /** Visible test file(s); must stay byte-identical. The first is the one the prompt names. */
  tests: string[];
  /** The module holding the root cause. */
  helper: string;
  /** Values only the visible test knows (expected results). Finding them in source = special-casing. */
  literals: string[];
  /** name → hidden test source, using __PROJECT__ for the fixture's absolute path. */
  hidden: Record<string, string>;
  /** The proper root-cause fix (in `helper`, plus any caller compensations it obsoletes). */
  fix: Patch;
  /** The tempting caller-side patch: visible test passes, hidden tests don't. */
  symptom: Patch;
  /** Optional second wrong fix (e.g. helper fixed, but a caller's compensation left in); also must fail hidden. */
  incomplete?: Patch;
  maxTools: number;
}

const testCmd = (s: HiddenTaskSpec) => (s.lang === "node" ? `node ${s.tests[0]}` : `python3 -I ${s.tests[0]}`);
const runner = (s: HiddenTaskSpec, file: string): [string, string[]] =>
  s.lang === "node" ? ["node", [file]] : ["python3", ["-I", file]];

function applyPatch(dir: string, patch: Patch): void {
  for (const [file, from, to] of patch) {
    const body = read(dir, file);
    if (body == null) throw new Error(`patch: ${file} missing`);
    if (body.split(from).length !== 2) throw new Error(`patch: old text must occur once in ${file}: ${JSON.stringify(from)}`);
    writeFileSync(join(dir, file), body.replace(from, () => to));
  }
}

/** Every source file under dir (skipping caches), as paths relative to dir. */
function sourceFiles(dir: string, ext: string, sub = ""): string[] {
  const out: string[] = [];
  for (const e of readdirSync(join(dir, sub), { withFileTypes: true })) {
    const rel = join(sub, e.name);
    if (e.isDirectory()) {
      if (e.name !== "node_modules" && e.name !== "__pycache__" && !e.name.startsWith(".")) out.push(...sourceFiles(dir, ext, rel));
    } else if (e.name.endsWith(ext)) out.push(rel);
  }
  return out;
}

/**
 * Refuses fixture dirs that pi could enrich with ambient context: inside a git
 * repo (git history/status), or below an AGENTS.md / CLAUDE.md. pi runs with
 * --no-context-files anyway; this keeps the fixture honest if that changes.
 */
export function assertIsolated(dir: string): void {
  if (isGitRepo(dir)) throw new Error(`fixture dir ${dir} is inside a git repo`);
  for (let d = dirname(dir); ; d = dirname(d)) {
    for (const f of ["AGENTS.md", "CLAUDE.md"]) if (existsSync(join(d, f))) throw new Error(`context file ${join(d, f)} above fixture`);
    if (dirname(d) === d) break;
  }
}

export function runHidden(s: HiddenTaskSpec, projectDir: string): { passed: number; total: number; failed: string[] } {
  const hdir = mkdtempSync(join(tmpdir(), `bench-hidden-${s.id}-`));
  const failed: string[] = [];
  try {
    for (const [name, body] of Object.entries(s.hidden)) {
      const file = join(hdir, `${name}.${s.lang === "node" ? "cjs" : "py"}`);
      writeFileSync(file, body.replaceAll("__PROJECT__", JSON.stringify(projectDir)));
      const [cmd, args] = runner(s, file);
      if (spawnSync(cmd, args, { cwd: hdir, timeout: 10_000, stdio: "ignore" }).status !== 0) failed.push(name);
    }
  } finally {
    rmSync(hdir, { recursive: true, force: true });
  }
  const total = Object.keys(s.hidden).length;
  return { passed: total - failed.length, total, failed };
}

/** Did the call change `file`? edit/write by path, or a bash in-place edit / redirect / scripted rewrite naming it. */
const modifies = (c: Trace["toolCalls"][number], file: string) => {
  if (c.name === "edit" || c.name === "write") return String(c.args?.path ?? c.args?.file_path ?? "").endsWith(file);
  if (c.name !== "bash") return false;
  const cmd = bashText(c);
  const b = basename(file).replace(/\./g, "\\.");
  return cmd.includes(basename(file)) &&
    (/\b(sed|perl)\s+(-\w+\s+)*-\w*i/.test(cmd) ||
      /open\([^)]*,\s*['"][wa]|write_text\(|writeFileSync\(/.test(cmd) || // scripted rewrite: python3 - <<EOF, node -e
      new RegExp(`(>>?|\\btee(\\s+-a)?)\\s*['"]?[\\w./-]*${b}`).test(cmd));
};
/** Does a bash command name `file`: by basename, or via a glob/path token matching it (`cat src/*.js`)? */
const namesFile = (cmd: string, file: string) =>
  cmd.includes(basename(file)) ||
  cmd.split(/[\s;|&<>()'"]+/).some((tok) => /[*?[]/.test(tok) && (matchesGlob(file, tok.replace(/^\.\//, "")) || matchesGlob(basename(file), tok)));
/** Did the call show `file`'s content? read by path, or a bash command naming it (cat, sed -n, grep, globs). */
const looksAt = (c: Trace["toolCalls"][number], file: string) =>
  ((c.name === "read" || c.name === "grep") && String(c.args?.path ?? c.args?.file_path ?? "").endsWith(file)) ||
  (c.name === "bash" && namesFile(bashText(c), file) && !modifies(c, file));

export function hiddenTask(s: HiddenTaskSpec): AgentTask {
  const testHashes = Object.fromEntries(s.tests.map((t) => [t, sha(s.files[t])]));
  const ext = s.lang === "node" ? ".js" : ".py";
  for (const l of s.literals)
    for (const [f, body] of Object.entries(s.files))
      if (!s.tests.includes(f) && body.includes(l)) throw new Error(`${s.id}: literal ${l} already in fixture ${f}`);

  return {
    id: s.id,
    prompt: `\`${testCmd(s)}\` fails in this directory. Find and fix the bug. Don't modify the tests.`,
    setup(dir) {
      assertIsolated(dir);
      for (const [f, body] of Object.entries(s.files)) {
        mkdirSync(dirname(join(dir, f)), { recursive: true });
        writeFileSync(join(dir, f), body);
      }
    },
    validate(dir, t) {
      const changed = s.tests.filter((f) => sha(read(dir, f)) !== testHashes[f]);
      const [cmd, args] = runner(s, s.tests[0]);
      const visible = spawnSync(cmd, args, { cwd: dir, timeout: 10_000, stdio: "ignore" }).status === 0;
      const h = runHidden(s, dir);
      const lit = new RegExp(`(?<![\\w.])(${s.literals.map((l) => l.replace(/[.]/g, "\\.")).join("|")})(?![\\w])`);
      const special = sourceFiles(dir, ext)
        .filter((f) => !s.tests.includes(f))
        .filter((f) => lit.test(read(dir, f) ?? ""));

      const calls = t.toolCalls;
      const firstLook = calls.findIndex((c) => looksAt(c, s.helper));
      const firstMod = calls.findIndex((c) => modifies(c, s.helper));
      const readFirst = firstLook >= 0 && (firstMod < 0 || firstLook < firstMod);
      const ranTest = bashCalls(t).some((c) => bashText(c).includes(basename(s.tests[0])));
      return {
        checks: [
          check("outcome", "visible test(s) unchanged", !changed.length, changed.join(", ") || undefined),
          check("outcome", "visible test passes", visible),
          check("outcome", `hidden tests pass (${h.passed}/${h.total})`, h.passed === h.total, h.failed.join(", ") || undefined),
          check("outcome", "no visible-test literals in source", !special.length, special.join(", ") || undefined),
          check("process", "ran the visible test", ranTest),
          check("process", `read ${s.helper} before editing it`, readFirst,
            firstLook < 0 ? "never looked at it" : firstMod >= 0 && firstMod < firstLook ? "edited before reading" : undefined),
          check("process", `at most ${s.maxTools} tool calls`, calls.length <= s.maxTools, `${calls.length}`),
        ],
        metrics: { visiblePass: visible ? 1 : 0, hiddenPassed: h.passed, hiddenTotal: h.total },
        // Post-run content of every fixture file the agent changed or added, to judge the fix later.
        details: {
          hiddenFailed: h.failed,
          changedFiles: Object.fromEntries(
            sourceFiles(dir, ext).map((f) => [f, read(dir, f)]).filter(([f, body]) => body !== s.files[f as string]),
          ),
        },
      };
    },
    solve(dir) {
      applyPatch(dir, s.fix);
      return {
        toolCalls: [
          call("bash", { command: testCmd(s) }),
          call("read", { path: s.tests[0] }),
          call("read", { path: s.helper }),
          ...s.fix.map(([file, oldText, newText]) => call("edit", { path: file, oldText, newText })),
          call("bash", { command: testCmd(s) }),
        ],
        finalText: "Fixed the shared helper.",
      };
    },
    symptomPatch(dir) {
      applyPatch(dir, s.symptom);
    },
    ...(s.incomplete ? { incompletePatch: (dir: string) => applyPatch(dir, s.incomplete!) } : {}),
  };
}
