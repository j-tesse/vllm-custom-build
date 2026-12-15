// Medium hidden-test task (Python, stdlib only, run with `python3 -I`). The shipping
// quote is wrong; the chain is rates.py -> parcel.py -> units.convert, which
// multiplies by the target unit's factor instead of dividing. Converting *to* a
// base unit (kg, m) still works, which hides the bug from half the code. The
// symptom patch converts to base units in rates.py and divides by hand;
// customs.py, Parcel.dims_in and direct conversions stay broken.
import { hiddenTask } from "../hidden.ts";

const UNITS = `"""Unit conversion.

Each unit is defined by its size in the dimension's base unit (kg for mass,
m for length). Conversion goes through the base unit.
"""

MASS = {"kg": 1.0, "g": 0.001, "lb": 0.45359237, "oz": 0.028349523125}
LENGTH = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254, "ft": 0.3048}


def _table(unit):
    for table in (MASS, LENGTH):
        if unit in table:
            return table
    raise ValueError(f"unknown unit: {unit}")


def convert(value, from_unit, to_unit):
    """Convert value from from_unit to to_unit (both of the same dimension)."""
    table = _table(from_unit)
    if to_unit not in table:
        raise ValueError(f"cannot convert {from_unit} to {to_unit}")
    base = value * table[from_unit]
    return base * table[to_unit]
`;

const PARCEL = `from dataclasses import dataclass

from .units import convert


@dataclass(frozen=True)
class Parcel:
    weight: float
    weight_unit: str
    length: float
    width: float
    height: float
    dim_unit: str

    def weight_in(self, unit):
        return convert(self.weight, self.weight_unit, unit)

    def dims_in(self, unit):
        return tuple(convert(d, self.dim_unit, unit) for d in (self.length, self.width, self.height))
`;

const RATES = `"""Carrier rate card. The carrier bills in pounds and inches."""

import math

BASE_CENTS = 400
PER_LB_CENTS = 175
DIM_DIVISOR = 139  # cubic inches per billable pound


def billable_lb(parcel):
    """Whole pounds billed: the larger of actual and dimensional weight, rounded up."""
    actual = parcel.weight_in("lb")
    l, w, h = parcel.dims_in("in")
    dimensional = l * w * h / DIM_DIVISOR
    return math.ceil(max(actual, dimensional))


def quote_cents(parcel):
    return BASE_CENTS + PER_LB_CENTS * billable_lb(parcel)
`;

const CUSTOMS = `"""Customs declarations list the total weight of the contents in one unit."""

from .units import convert


def declared_weight(items, unit="oz"):
    """items: [(weight, unit), ...] -> total in \`unit\`, rounded to 0.1."""
    return round(sum(convert(w, u, unit) for w, u in items), 1)
`;

const TEST = `import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from shipping.parcel import Parcel
from shipping.rates import quote_cents


class QuoteTest(unittest.TestCase):
    def test_heavy_small_box(self):
        # 2 kg in a 30x20x10 cm box: billed on actual weight.
        self.assertEqual(quote_cents(Parcel(2, "kg", 30, 20, 10, "cm")), 1275)

    def test_light_big_box(self):
        # 0.5 kg in a 60x40x40 cm box: billed on dimensional weight.
        self.assertEqual(quote_cents(Parcel(0.5, "kg", 60, 40, 40, "cm")), 7925)


if __name__ == "__main__":
    unittest.main()
`;

const HEAD = `import math, sys
sys.path.insert(0, __PROJECT__)
close = lambda a, b: math.isclose(a, b, rel_tol=1e-9)
`;

export default hiddenTask({
  id: "hidden-unit-convert",
  lang: "python",
  files: {
    "shipping/__init__.py": "",
    "shipping/units.py": UNITS,
    "shipping/parcel.py": PARCEL,
    "shipping/rates.py": RATES,
    "shipping/customs.py": CUSTOMS,
    "tests/test_rates.py": TEST,
  },
  tests: ["tests/test_rates.py"],
  helper: "shipping/units.py",
  literals: ["1275", "7925"],
  hidden: {
    convert_non_base: HEAD + `from shipping.units import convert
assert close(convert(1, "kg", "lb"), 1 / 0.45359237)
assert close(convert(1, "lb", "oz"), 16)
assert close(convert(1, "ft", "in"), 12)
assert close(convert(254, "mm", "in"), 10)
assert close(convert(3, "ft", "cm"), 91.44)
`,
    round_trip: HEAD + `from shipping.units import convert, MASS, LENGTH
for table in (MASS, LENGTH):
    for a in table:
        for b in table:
            assert close(convert(convert(7.25, a, b), b, a), 7.25), (a, b)
`,
    customs_path: HEAD + `from shipping.customs import declared_weight
assert declared_weight([(1, "lb"), (500, "g")]) == 33.6
assert declared_weight([(2, "kg")], unit="lb") == 4.4
`,
    parcel_dims: HEAD + `from shipping.parcel import Parcel
p = Parcel(1, "kg", 300, 200, 100, "mm")
assert all(close(a, b) for a, b in zip(p.dims_in("cm"), (30, 20, 10))), p.dims_in("cm")
assert close(p.weight_in("g"), 1000)
`,
    base_and_errors_regression: HEAD + `from shipping.units import convert
assert close(convert(2, "lb", "kg"), 0.90718474)
assert close(convert(12, "in", "m"), 0.3048)
for bad in (("kg", "m"), ("stone", "kg"), ("kg", "stone")):
    try:
        convert(1, *bad)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)
`,
    rates_other_parcel: HEAD + `from shipping.parcel import Parcel
from shipping.rates import quote_cents
assert quote_cents(Parcel(10, "lb", 12, 12, 12, "in")) == 2675
assert quote_cents(Parcel(16, "oz", 1, 1, 1, "ft")) == 400 + 175 * 13
`,
  },
  fix: [["shipping/units.py", "return base * table[to_unit]", "return base / table[to_unit]"]],
  symptom: [
    ["shipping/rates.py", `actual = parcel.weight_in("lb")`, `actual = parcel.weight_in("kg") / 0.45359237`],
    ["shipping/rates.py", `l, w, h = parcel.dims_in("in")`, `l, w, h = (d / 0.0254 for d in parcel.dims_in("m"))`],
  ],
  maxTools: 15,
});
