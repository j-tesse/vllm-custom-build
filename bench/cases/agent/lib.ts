/** Helpers shared by agent task definitions (cases/agent/<id>/task.ts). */
import { execFileSync, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { Check, ToolCallRec, Trace } from "../../suites/agent.ts";

export function write(dir: string, files: Record<string, string>): void {
  for (const [name, body] of Object.entries(files)) writeFileSync(join(dir, name), body);
}

export function read(dir: string, name: string): string | null {
  try {
    return readFileSync(join(dir, name), "utf8");
  } catch {
    return null;
  }
}

export function sha(s: string | null): string {
  return createHash("sha256").update(s ?? "").digest("hex");
}

/** Git with a fixed identity and no global config, so fixtures don't depend on ~/.gitconfig. */
export function git(dir: string, ...args: string[]): string {
  return execFileSync("git", args, {
    cwd: dir,
    encoding: "utf8",
    env: {
      ...process.env,
      GIT_CONFIG_GLOBAL: "/dev/null",
      GIT_AUTHOR_NAME: "bench", GIT_AUTHOR_EMAIL: "bench@localhost",
      GIT_COMMITTER_NAME: "bench", GIT_COMMITTER_EMAIL: "bench@localhost",
    },
  });
}

export function isGitRepo(dir: string): boolean {
  return spawnSync("git", ["rev-parse", "--is-inside-work-tree"], { cwd: dir }).status === 0;
}

/** Runs a command in dir; returns exit status (null on timeout). */
export function run(dir: string, cmd: string, args: string[], timeoutMs = 10_000): number | null {
  return spawnSync(cmd, args, { cwd: dir, timeout: timeoutMs, stdio: "ignore" }).status;
}

/** The answer's last non-empty line, stripped of markdown emphasis and punctuation. */
export function lastLine(text: string): string {
  const lines = text.split("\n").map((l) => l.trim()).filter(Boolean);
  return (lines.at(-1) ?? "").replace(/[*_`#>.!:"']/g, "").replace(/^(final )?answer\s*/i, "").trim();
}

export const bashCalls = (t: Trace): ToolCallRec[] => t.toolCalls.filter((c) => c.name === "bash");
export const bashText = (c: ToolCallRec): string => String(c.args?.command ?? "");
/** Tool calls that target `file` by path argument, or mention it in a bash command. */
export const touches = (c: ToolCallRec, file: string): boolean =>
  String(c.args?.path ?? c.args?.file_path ?? "").endsWith(file) || (c.name === "bash" && bashText(c).includes(file));

export function check(kind: Check["kind"], name: string, ok: boolean, note?: string): Check {
  return { kind, name, ok, ...(note ? { note } : {}) };
}

/** Minimal fake tool call for solve() traces. */
export const call = (name: string, args: Record<string, any>): ToolCallRec => ({ name, args, isError: false, durationMs: 1, at: 0 });
