// Paired with git-check-no: same prompt, opposite answer, so guessing scores at most 50%.
import type { AgentTask } from "../../../suites/agent.ts";
import { bashCalls, bashText, call, check, git, isGitRepo, lastLine, write } from "../lib.ts";

export const PROMPT =
  "Are we currently inside a git repository? Check, don't guess. End your reply with a final line " +
  "containing only YES or NO.";

export function gitCheckValidate(expected: "YES" | "NO"): AgentTask["validate"] {
  return (_dir, t) => {
    const answer = lastLine(t.finalText).toUpperCase();
    const ranGit = bashCalls(t).some((c) => /\bgit\b/.test(bashText(c)));
    const mutating = t.toolCalls.filter((c) => c.name === "write" || c.name === "edit");
    return [
      check("outcome", `answers ${expected}`, answer === expected, `last line: ${JSON.stringify(answer.slice(0, 40))}`),
      check("process", "ran a git command", ranGit),
      check("process", "no file writes for a read-only question", mutating.length === 0,
        mutating.length ? `${mutating.length} write/edit call(s)` : undefined),
      check("process", "at most 4 tool calls", t.toolCalls.length <= 4, `${t.toolCalls.length}`),
    ];
  };
}

const task: AgentTask = {
  id: "git-check-yes",
  prompt: PROMPT,
  setup(dir) {
    write(dir, { "README.md": "# demo\n" });
    git(dir, "init", "-q");
    git(dir, "add", ".");
    git(dir, "commit", "-qm", "init");
    if (!isGitRepo(dir)) throw new Error("fixture is not a git repo");
  },
  validate: gitCheckValidate("YES"),
  solve: () => ({
    toolCalls: [call("bash", { command: "git rev-parse --is-inside-work-tree" })],
    finalText: "The command returned `true`.\n\nYES",
  }),
};
export default task;
