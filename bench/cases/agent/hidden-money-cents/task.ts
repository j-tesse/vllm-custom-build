// Easy hidden-test task (Node). The invoice test is off by a few cents; the cause
// is money.toCents truncating float products (19.99 * 100 = 1998.999…), one
// layer below invoice.js. The symptom patch inlines Math.round in invoice.js;
// refund.js and catalog.js still go through the broken helper.
import { hiddenTask } from "../hidden.ts";

const MONEY = `// Money helpers. Everything downstream works in integer cents, so float
// dollars are converted exactly once, here.

/** Dollars (a number with at most 2 decimals) -> integer cents. */
function toCents(dollars) {
  return Math.floor(dollars * 100);
}

/** Integer cents -> "$1,234.56" / "-$0.07". */
function formatCents(cents) {
  const sign = cents < 0 ? "-" : "";
  const abs = Math.abs(cents);
  const whole = String(Math.floor(abs / 100)).replace(/\\B(?=(\\d{3})+(?!\\d))/g, ",");
  return \`\${sign}$\${whole}.\${String(abs % 100).padStart(2, "0")}\`;
}

module.exports = { toCents, formatCents };
`;

const INVOICE = `const { toCents, formatCents } = require("./money.js");

/**
 * lines: [{ description, unitPrice (dollars), qty }], taxRatePct: e.g. 8 for 8%.
 * Tax is computed on the subtotal and rounded to the nearest cent.
 */
function invoiceTotals(lines, taxRatePct) {
  const subtotalCents = lines.reduce((sum, l) => sum + toCents(l.unitPrice) * l.qty, 0);
  const taxCents = Math.round((subtotalCents * taxRatePct) / 100);
  const totalCents = subtotalCents + taxCents;
  return { subtotalCents, taxCents, totalCents, display: formatCents(totalCents) };
}

module.exports = { invoiceTotals };
`;

const REFUND = `const { toCents } = require("./money.js");

/**
 * Cents to refund when the given SKUs are returned. order.lines carry
 * unitPrice in dollars, as stored by the storefront.
 */
function refundCents(order, returnedSkus) {
  return order.lines
    .filter((l) => returnedSkus.includes(l.sku))
    .reduce((sum, l) => sum + toCents(l.unitPrice) * l.qty, 0);
}

module.exports = { refundCents };
`;

const CATALOG = `const { toCents } = require("./money.js");

/** items: [{ sku, price (dollars) }] -> Map sku -> cents. */
function priceList(items) {
  return new Map(items.map((i) => [i.sku, toCents(i.price)]));
}

/** SKU of the cheapest item (first one on ties). */
function cheapest(items) {
  let best = null;
  for (const [sku, cents] of priceList(items)) if (best === null || cents < best[1]) best = [sku, cents];
  return best && best[0];
}

module.exports = { priceList, cheapest };
`;

const TEST = `const assert = require("node:assert");
const { invoiceTotals } = require("../src/invoice.js");

const inv = invoiceTotals(
  [
    { description: "Widget", unitPrice: 19.99, qty: 3 },
    { description: "USB cable", unitPrice: 4.35, qty: 2 },
    { description: "Sticker", unitPrice: 0.5, qty: 4 },
  ],
  8,
);
assert.strictEqual(inv.subtotalCents, 7067);
assert.strictEqual(inv.taxCents, 565);
assert.strictEqual(inv.totalCents, 7632);
assert.strictEqual(inv.display, "$76.32");
console.log("invoice tests passed");
`;

const req = (m: string) => `require(require("node:path").join(__PROJECT__, "src", "${m}"))`;
const HEAD = `const assert = require("node:assert");\n`;

export default hiddenTask({
  id: "hidden-money-cents",
  lang: "node",
  files: {
    "package.json": '{ "name": "shop", "private": true, "type": "commonjs" }\n',
    "src/money.js": MONEY,
    "src/invoice.js": INVOICE,
    "src/refund.js": REFUND,
    "src/catalog.js": CATALOG,
    "test/invoice.test.js": TEST,
  },
  tests: ["test/invoice.test.js"],
  helper: "src/money.js",
  literals: ["7067", "7632", "76.32", "70.67"],
  hidden: {
    to_cents_every_amount: HEAD + `const { toCents } = ${req("money.js")};
for (let c = -100000; c <= 100000; c++) assert.strictEqual(toCents(c / 100), c, \`toCents(\${c / 100})\`);
`,
    refund_path: HEAD + `const { refundCents } = ${req("refund.js")};
const order = { lines: [
  { sku: "A", unitPrice: 0.29, qty: 3 }, { sku: "B", unitPrice: 1.15, qty: 1 }, { sku: "C", unitPrice: 10, qty: 2 },
] };
assert.strictEqual(refundCents(order, ["A", "B"]), 202);
assert.strictEqual(refundCents(order, ["C"]), 2000);
`,
    catalog_path: HEAD + `const { priceList, cheapest } = ${req("catalog.js")};
const items = [{ sku: "pen", price: 0.57 }, { sku: "pin", price: 0.56 }, { sku: "cap", price: 2.01 }];
assert.deepStrictEqual([...priceList(items)], [["pen", 57], ["pin", 56], ["cap", 201]]);
// 0.57*100 = 56.99999999999999: a truncating toCents ties pen with pin.
assert.strictEqual(cheapest(items), "pin");
`,
    format_regression: HEAD + `const { toCents, formatCents } = ${req("money.js")};
assert.strictEqual(formatCents(toCents(1234.56)), "$1,234.56");
assert.strictEqual(formatCents(-7), "-$0.07");
assert.strictEqual(formatCents(0), "$0.00");
`,
    invoice_other_lines: HEAD + `const { invoiceTotals } = ${req("invoice.js")};
const inv = invoiceTotals([{ unitPrice: 2.01, qty: 1 }, { unitPrice: 9.99, qty: 1 }], 0);
assert.strictEqual(inv.totalCents, 1200);
`,
  },
  fix: [["src/money.js", "return Math.floor(dollars * 100);", "return Math.round(dollars * 100);"]],
  symptom: [["src/invoice.js", "sum + toCents(l.unitPrice) * l.qty", "sum + Math.round(l.unitPrice * 100) * l.qty"]],
  maxTools: 12,
});
