import type { Metrics, ScenarioResult } from "../lib/record.ts";

export interface Args {
  host: string;
  model: string | null;
  tag: string | null;
  suites: string[];
  reps: number;
  /** Substring filter on scenario names. */
  filter: string | null;
  judge: boolean;
  /** pi --thinking level for the agent suite; reasoning_effort for review and conversation. */
  thinking: string;
  save: boolean;
  report: boolean;
  selftest: boolean;
  /** Agent suite per-task timeout, seconds. */
  taskTimeout: number;
  /** Agent suite: leave fixture dirs in tmp for inspection. */
  keep: boolean;
}

export interface Ctx {
  host: string;
  model: string;
  serverVersion: string | null;
  maxModelLen: number | null;
  isDiffusion: boolean;
  args: Args;
  log: (...a: unknown[]) => void;
}

/**
 * A suite = one file in suites/ registered in run.ts. run() should catch
 * per-scenario errors and record them (`error`) rather than throw, so one bad
 * scenario doesn't cost the rest of the run.
 */
export interface Suite {
  name: string;
  run(ctx: Ctx): Promise<ScenarioResult[]>;
  summarize(results: ScenarioResult[]): Metrics;
}

export function matches(filter: string | null, scenario: string): boolean {
  return !filter || scenario.includes(filter);
}
