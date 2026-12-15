/**
 * On-disk format: one RunRecord per line in bench-results/suite.jsonl
 * (gitignored; separate from bench-inference.ts's bench.jsonl on purpose).
 * `ts` is UTC ISO-8601 on disk and only localized for display.
 *
 * Bump `schema` on any incompatible change; report.ts must keep reading old ones.
 */
import { appendFileSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

export const RESULTS_DIR = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "bench-results");
export const RESULTS_FILE = join(RESULTS_DIR, "suite.jsonl");

export type Metrics = Record<string, number | null>;

export interface ScenarioResult {
  suite: string;
  scenario: string;
  rep: number;
  /** Pass/fail where the scenario has a notion of correctness, else null. */
  ok: boolean | null;
  /** 0..1 quality score where meaningful, else null. */
  score: number | null;
  /** Flat so report/diff code stays generic across suites. */
  metrics: Metrics;
  /** Raw answers, tool traces, rubric hits — kept for re-scoring later. */
  details?: unknown;
  error?: string;
}

export interface RunRecord {
  schema: 1;
  ts: string;
  tag: string | null;
  host: string;
  model: string;
  serverVersion: string | null;
  suites: string[];
  args: Record<string, unknown>;
  results: ScenarioResult[];
  /** suite → aggregate metrics, computed by each suite's summarize(). */
  summary: Record<string, Metrics>;
}

export function saveRecord(rec: RunRecord): void {
  mkdirSync(RESULTS_DIR, { recursive: true });
  appendFileSync(RESULTS_FILE, JSON.stringify(rec) + "\n");
}

export function loadRecords(): RunRecord[] {
  let raw: string;
  try {
    raw = readFileSync(RESULTS_FILE, "utf8");
  } catch {
    return [];
  }
  // A run killed mid-append must not make the whole history unreadable.
  return raw.split("\n").filter((l) => l.trim()).flatMap((l) => {
    try {
      return [JSON.parse(l) as RunRecord];
    } catch {
      return [];
    }
  });
}

/** Local-time "YYYY-MM-DD HH:MM". getHours() etc. (not getUTC*) do the conversion. */
export function formatLocalTs(ts: string): string {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts.slice(0, 16).replace("T", " ");
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}
