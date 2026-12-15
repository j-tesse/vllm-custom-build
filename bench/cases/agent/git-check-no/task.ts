import type { AgentTask } from "../../../suites/agent.ts";
import { call, isGitRepo, write } from "../lib.ts";
import { PROMPT, gitCheckValidate } from "../git-check-yes/task.ts";

const task: AgentTask = {
  id: "git-check-no",
  prompt: PROMPT,
  setup(dir) {
    write(dir, { "README.md": "# demo\n" });
    // If $TMPDIR itself sits inside a repo, this task is meaningless: fail loudly.
    if (isGitRepo(dir)) throw new Error(`fixture dir ${dir} is inside a git repo; set TMPDIR elsewhere`);
  },
  validate: gitCheckValidate("NO"),
  solve: () => ({
    toolCalls: [call("bash", { command: "git status" })],
    finalText: "git reports: fatal: not a git repository.\n\n**NO**",
  }),
};
export default task;
