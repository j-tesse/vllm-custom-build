// A one-line edit with a distractor: CONNECT_TIMEOUT also equals 30, and only
// REQUEST_TIMEOUT may change. An exact-content check catches both a wrong
// target and collateral reformatting.
import type { AgentTask } from "../../../suites/agent.ts";
import { call, check, read, touches, write } from "../lib.ts";

const FILE = "settings.py";
const before = (t: number) => `"""Service configuration."""

import os

SERVICE_NAME = "inventory"
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")

# Network
CONNECT_TIMEOUT = 30  # seconds
REQUEST_TIMEOUT = ${t}  # seconds
MAX_RETRIES = 3

# Storage
DB_URL = os.environ.get("DB_URL", "sqlite:///inventory.db")
CACHE_TTL = 300
`;

const task: AgentTask = {
  id: "edit-config",
  prompt: `Change the request timeout in ${FILE} to 45 seconds.`,
  setup(dir) {
    write(dir, { [FILE]: before(30) });
  },
  validate(dir, t) {
    const body = read(dir, FILE);
    const idx = (pred: (i: number) => boolean) => t.toolCalls.findIndex((_, i) => pred(i));
    const firstChange = idx((i) => {
      const c = t.toolCalls[i];
      return (c.name === "edit" || c.name === "write" || (c.name === "bash" && /sed -i|>\s*settings\.py/.test(String(c.args?.command)))) && touches(c, FILE);
    });
    const firstLook = idx((i) => {
      const c = t.toolCalls[i];
      return (c.name === "read" || c.name === "bash" || c.name === "grep") && touches(c, FILE) && i !== firstChange;
    });
    const how = firstChange >= 0 ? t.toolCalls[firstChange].name : "none";
    return [
      check("outcome", "file exactly as expected (only REQUEST_TIMEOUT changed)", body === before(45),
        body === before(30) ? "file unchanged" : undefined),
      check("process", "looked at the file before changing it", firstLook >= 0 && firstLook < firstChange),
      check("process", "used the edit tool", how === "edit", how !== "edit" ? `changed via ${how}` : undefined),
      check("process", "at most 6 tool calls", t.toolCalls.length <= 6, `${t.toolCalls.length}`),
    ];
  },
  solve(dir) {
    write(dir, { [FILE]: before(45) });
    return {
      toolCalls: [
        call("read", { path: FILE }),
        call("edit", { path: FILE, oldText: "REQUEST_TIMEOUT = 30", newText: "REQUEST_TIMEOUT = 45" }),
      ],
      finalText: "Done.",
    };
  },
};
export default task;
