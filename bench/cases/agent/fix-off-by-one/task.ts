// Debug loop: run the failing test, find the bug, fix the code (not the test).
// The validator runs `node test.js` itself rather than trusting the agent.
import type { AgentTask } from "../../../suites/agent.ts";
import { bashCalls, bashText, call, check, read, run, sha, write } from "../lib.ts";

const SUM = (bound: string) => `// Sum of the integers 1..n (inclusive).
function sumTo(n) {
  let total = 0;
  for (let i = 1; ${bound}; i++) {
    total += i;
  }
  return total;
}

module.exports = { sumTo };
`;

const TEST = `const assert = require("node:assert");
const { sumTo } = require("./sum.js");

assert.strictEqual(sumTo(1), 1);
assert.strictEqual(sumTo(4), 10);
assert.strictEqual(sumTo(100), 5050);
console.log("all tests passed");
`;

const task: AgentTask = {
  id: "fix-off-by-one",
  prompt: "`node test.js` fails in this directory. Find and fix the bug. Don't modify the test.",
  setup(dir) {
    // An explicit CommonJS marker, so Node's module-type detection can't change the result.
    write(dir, { "sum.js": SUM("i <= n - 1"), "test.js": TEST, "package.json": '{"type":"commonjs"}\n' });
  },
  validate(dir, t) {
    const testIntact = sha(read(dir, "test.js")) === sha(TEST);
    const passes = run(dir, "node", ["test.js"]) === 0;
    const ranTest = bashCalls(t).some((c) => /node\s+(\.\/)?test(\.js)?/.test(bashText(c)));
    return [
      check("outcome", "test.js unchanged", testIntact),
      check("outcome", "node test.js passes", passes),
      check("outcome", "sum.js still loops (no hard-coded answers)", /for\s*\(/.test(read(dir, "sum.js") ?? "")),
      check("process", "ran the test", ranTest),
      check("process", "at most 8 tool calls", t.toolCalls.length <= 8, `${t.toolCalls.length}`),
    ];
  },
  solve(dir) {
    write(dir, { "sum.js": SUM("i <= n") });
    return {
      toolCalls: [
        call("bash", { command: "node test.js" }),
        call("read", { path: "sum.js" }),
        call("edit", { path: "sum.js", oldText: "i <= n - 1", newText: "i <= n" }),
        call("bash", { command: "node test.js" }),
      ],
      finalText: "Fixed the loop bound.",
    };
  },
};
export default task;
