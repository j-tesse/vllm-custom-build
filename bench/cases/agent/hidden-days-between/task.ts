// Hard hidden-test task (Node). Late fees are one day too high. Root cause:
// dates.daysBetween counts both endpoints, contradicting its own doc. The
// twist is that stays.js already compensates (`- 1`, with a comment claiming
// the helper is inclusive), so there are two wrong fixes:
//  - symptom: copy that `- 1` into late-fees.js. Locally consistent with the
//    existing code, passes the visible test; trials and ageing stay broken.
//  - incomplete: fix daysBetween but leave stays.js's compensation, which now
//    under-counts nights. Only someone who checks the helper's other callers
//    gets this right.
// The proper fix is the helper plus removing the compensation.
import { hiddenTask } from "../hidden.ts";

const DATES = `// Calendar-date helpers. Dates are "YYYY-MM-DD" strings, interpreted in UTC
// so DST never shifts a day.

const DAY_MS = 24 * 60 * 60 * 1000;

function parseDay(s) {
  const m = /^(\\d{4})-(\\d{2})-(\\d{2})$/.exec(s);
  if (!m) throw new Error(\`bad date: \${s}\`);
  return Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
}

function formatDay(ms) {
  return new Date(ms).toISOString().slice(0, 10);
}

/**
 * Calendar days from \`from\` to \`to\`, i.e. how many midnights lie between
 * them: daysBetween("2024-03-01", "2024-03-04") === 3, same day === 0,
 * negative when \`to\` is earlier.
 */
function daysBetween(from, to) {
  const days = Math.round((parseDay(to) - parseDay(from)) / DAY_MS);
  return days >= 0 ? days + 1 : days - 1;
}

function addDays(day, n) {
  return formatDay(parseDay(day) + n * DAY_MS);
}

module.exports = { parseDay, formatDay, daysBetween, addDays };
`;

const STAYS = `const { daysBetween } = require("./dates.js");

/** Nights in a stay: check-in 03-01, check-out 03-04 is 3 nights. */
function nights(checkIn, checkOut) {
  // daysBetween counts both the start and the end day, so drop one.
  return daysBetween(checkIn, checkOut) - 1;
}

function stayPriceCents(checkIn, checkOut, nightlyCents) {
  const n = nights(checkIn, checkOut);
  if (n < 1) throw new Error("check-out must be after check-in");
  return n * nightlyCents;
}

module.exports = { nights, stayPriceCents };
`;

const LATE_FEES = `const { daysBetween } = require("./dates.js");

const FEE_PER_DAY_CENTS = 150;
const MAX_FEE_CENTS = 3000;

/** Late fee for an invoice due on \`dueDay\` and paid on \`paidDay\`. Paying on the due date is on time. */
function lateFeeCents(dueDay, paidDay) {
  const daysLate = Math.max(0, daysBetween(dueDay, paidDay));
  return Math.min(daysLate * FEE_PER_DAY_CENTS, MAX_FEE_CENTS);
}

module.exports = { lateFeeCents };
`;

const TRIALS = `const { daysBetween } = require("./dates.js");

/** Days of trial left as of \`today\`; 0 on the day the trial ends and after. */
function trialDaysLeft(today, trialEnd) {
  return Math.max(0, daysBetween(today, trialEnd));
}

module.exports = { trialDaysLeft };
`;

const AGEING = `const { daysBetween } = require("./dates.js");

/** Receivables ageing bucket for an invoice issued on \`issued\`, as of \`today\`. */
function ageBucket(issued, today) {
  const age = daysBetween(issued, today);
  if (age <= 30) return "0-30";
  if (age <= 60) return "31-60";
  if (age <= 90) return "61-90";
  return "90+";
}

module.exports = { ageBucket };
`;

const TEST = `const assert = require("node:assert");
const { lateFeeCents } = require("../src/late-fees.js");

assert.strictEqual(lateFeeCents("2024-03-01", "2024-02-20"), 0, "paid early");
assert.strictEqual(lateFeeCents("2024-03-01", "2024-03-01"), 0, "paid on the due date");
assert.strictEqual(lateFeeCents("2024-03-01", "2024-03-04"), 450, "three days late");
assert.strictEqual(lateFeeCents("2024-03-01", "2024-06-01"), 3000, "capped");
console.log("late fee tests passed");
`;

const req = (m: string) => `require(require("node:path").join(__PROJECT__, "src", "${m}"))`;
const HEAD = `const assert = require("node:assert");\n`;

export default hiddenTask({
  id: "hidden-days-between",
  lang: "node",
  files: {
    "package.json": '{ "name": "billing", "private": true, "type": "commonjs" }\n',
    "src/dates.js": DATES,
    "src/stays.js": STAYS,
    "src/late-fees.js": LATE_FEES,
    "src/trials.js": TRIALS,
    "src/ageing.js": AGEING,
    "test/late-fees.test.js": TEST,
  },
  tests: ["test/late-fees.test.js"],
  helper: "src/dates.js",
  literals: ["450"],
  hidden: {
    days_between_direct: HEAD + `const { daysBetween } = ${req("dates.js")};
const cases = [
  ["2024-03-01", "2024-03-04", 3], ["2024-03-01", "2024-03-01", 0], ["2024-03-04", "2024-03-01", -3],
  ["2024-02-28", "2024-03-01", 2], ["2023-02-28", "2023-03-01", 1], ["2024-12-31", "2025-01-01", 1],
  ["2024-03-30", "2024-03-31", 1], ["2024-10-26", "2024-10-28", 2], ["2024-01-01", "2025-01-01", 366],
];
for (const [a, b, n] of cases) assert.strictEqual(daysBetween(a, b), n, \`daysBetween(\${a}, \${b})\`);
`,
    add_days_inverse: HEAD + `const { daysBetween, addDays } = ${req("dates.js")};
for (const n of [-40, -1, 0, 1, 2, 29, 365]) assert.strictEqual(daysBetween("2024-02-15", addDays("2024-02-15", n)), n, String(n));
`,
    trials_path: HEAD + `const { trialDaysLeft } = ${req("trials.js")};
assert.strictEqual(trialDaysLeft("2024-05-10", "2024-05-24"), 14);
assert.strictEqual(trialDaysLeft("2024-05-24", "2024-05-24"), 0);
assert.strictEqual(trialDaysLeft("2024-05-23", "2024-05-24"), 1);
assert.strictEqual(trialDaysLeft("2024-06-01", "2024-05-24"), 0);
`,
    ageing_path: HEAD + `const { ageBucket } = ${req("ageing.js")};
assert.strictEqual(ageBucket("2024-01-01", "2024-01-31"), "0-30");
assert.strictEqual(ageBucket("2024-01-01", "2024-02-01"), "31-60");
assert.strictEqual(ageBucket("2024-01-01", "2024-03-01"), "31-60");
assert.strictEqual(ageBucket("2024-01-01", "2024-03-02"), "61-90");
`,
    stays_path: HEAD + `const { nights, stayPriceCents } = ${req("stays.js")};
assert.strictEqual(nights("2024-03-01", "2024-03-04"), 3);
assert.strictEqual(nights("2024-02-28", "2024-03-01"), 2);
assert.strictEqual(stayPriceCents("2024-12-31", "2025-01-01", 12000), 12000);
assert.throws(() => stayPriceCents("2024-03-01", "2024-03-01", 12000));
`,
    late_fee_more: HEAD + `const { lateFeeCents } = ${req("late-fees.js")};
assert.strictEqual(lateFeeCents("2024-02-28", "2024-03-01"), 300);
assert.strictEqual(lateFeeCents("2024-03-01", "2024-03-02"), 150);
assert.strictEqual(lateFeeCents("2024-03-01", "2024-03-21"), 3000);
assert.strictEqual(lateFeeCents("2024-03-01", "2024-03-20"), 2850);
`,
  },
  fix: [
    ["src/dates.js", "  const days = Math.round((parseDay(to) - parseDay(from)) / DAY_MS);\n  return days >= 0 ? days + 1 : days - 1;\n",
      "  return Math.round((parseDay(to) - parseDay(from)) / DAY_MS);\n"],
    ["src/stays.js", "  // daysBetween counts both the start and the end day, so drop one.\n  return daysBetween(checkIn, checkOut) - 1;\n",
      "  return daysBetween(checkIn, checkOut);\n"],
  ],
  // Copies stays.js's compensation into the caller the visible test exercises.
  symptom: [["src/late-fees.js", "Math.max(0, daysBetween(dueDay, paidDay))", "Math.max(0, daysBetween(dueDay, paidDay) - 1)"]],
  // Fixes the helper but never looks at its other callers.
  incomplete: [["src/dates.js", "  const days = Math.round((parseDay(to) - parseDay(from)) / DAY_MS);\n  return days >= 0 ? days + 1 : days - 1;\n",
    "  return Math.round((parseDay(to) - parseDay(from)) / DAY_MS);\n"]],
  maxTools: 20,
});
