"""Exact mathematical spot checks for the manually revised identities.

These checks validate selected formulas and edge cases, not model transfer.
"""

import hashlib
import json
import math
from fractions import Fraction

import sympy as s

from common.paths import OUTPUT, ROOT

DATA = ROOT / "data/skills"
OUT = OUTPUT / "skill"
checks = []


def check(gid, name, condition):
    """Assert that a named check for a skill holds and record it."""
    assert bool(condition), (gid, name)
    checks.append(dict(group_id=gid, check=name, passed=True))


# Zero-image observations and nonzero directions.
v = s.Matrix([2, 0])
u = s.Matrix([0, 1])
w = s.Matrix([3, 4])
p = (w.dot(u) / u.dot(u)) * u
check(
    "C0014-G1",
    "Zero known projection in R² recovers perpendicular line",
    v.dot(u) == 0 and p == s.Matrix([0, 4]),
)
check("C0014-G2", "Opposite-image reflection branch", 2 * p - w == s.Matrix([-3, 4]))
check("C0036-G1", "Nilpotent λ=0 branch", s.Matrix([[0, 1], [0, 0]]) ** 2 == s.zeros(2))

for a in range(-3, 4):
    for d in (-3, -1, 1, 3):
        for n in range(1, 9):
            seq = [a + i * d for i in range(n)]
            direct = sum((-1) ** i * t * t for i, t in enumerate(seq))
            paired = n // 2 * 2
            computed = -d * sum(seq[:paired]) + (seq[-1] ** 2 if n % 2 else 0)
            assert direct == computed
check(
    "C0180-G1",
    "224 alternating-square sequences with both step signs and odd/even counts",
    True,
)

x = s.symbols("x", real=True)
for m, n, A, B in [(1, 2, 1234, 12), (0, 2, 12, 0), (2, 1, 1207, 120)]:
    f = Fraction(A - B, 10**m * (10**n - 1))
    assert (10 ** (m + n) - 10**m) * f == A - B
check("C0253-G1", "Nonrepeating-prefix multiplier cancels the recurring tail exactly", True)
check(
    "C0356-G1",
    "Even root retains absolute value",
    s.sqrt(s.Rational(-3, 2) ** 2) == s.Rational(3, 2),
)
check(
    "C0362-G1",
    "Extracted denominator coefficient retained",
    s.simplify(5 / (3 * s.sqrt(12)) - 5 * s.sqrt(3) / 18) == 0,
)
check(
    "C0276-G2",
    "General m coefficient retained",
    s.simplify(7 / (5 * s.sqrt(18)) - 7 * s.sqrt(2) / 30) == 0,
)
coefficient = s.expand((1 - 2 * x * x) ** 5).coeff(x, 4)
check(
    "C0364-G1",
    "Weighted monomial exponents matched to binomial index",
    coefficient == s.binomial(5, 2) * (-2) ** 2 == 40,
)
check(
    "C0471-G1",
    "Reverse reciprocal doubling with even real exponent",
    s.sqrt(s.Integer(23) + 2) == 5,
)
check(
    "C0471-G1",
    "Reverse doubling may require negative branch for odd exponent",
    s.Rational(-2) + s.Rational(-1, 2) == -s.sqrt((s.Rational(-2) + s.Rational(-1, 2)) ** 2),
)

# Denominator holes remain excluded after cancellation.
original = 1 / (x * (x + 1)) + 1 / ((x + 1) * (x + 2))
check(
    "C0570-G1",
    "Canceled hole remains relevant to sign inequality",
    s.cancel(original - 2 / (x * (x + 2))) == 0
    and (2 / (x * (x + 2))).subs(x, -1) < s.Rational(1, 3),
)
check("C0499-G1", "cot defined where tangent is undefined", s.cos(s.pi / 2) / s.sin(s.pi / 2) == 0)
check(
    "C0731-G1",
    "Opposite squares can describe two lines",
    s.expand((x - s.Symbol("y")) * (x + s.Symbol("y"))) == x * x - s.Symbol("y") ** 2,
)


# The cycle of the rational map cannot restore a prior excluded input.
def f(t):
    """Apply the rational map t -> 1/(1-t), whose third iterate is the identity."""
    return 1 / (1 - t)


check(
    "C0683-G1",
    "Threefold Möbius identity has original holes",
    s.cancel(f(f(f(x)))) == x and f(s.Integer(0)) == 1,
)
check(
    "C1009-G1",
    "One quadratic coefficient zero can yield parallel lines",
    s.solve(x * x - 1, x) == [-1, 1],
)
check("C0687-G1", "Empty integer interval detected", math.ceil(0.2) > math.floor(0.8))
check("C0136-G1", "Even-power logarithm permits negative root", s.log(s.Integer(-2) ** 2, 2) == 2)

# Arbitrary small arithmetic values here are formula checks, not benchmark tasks.
for m in range(2, 20):
    for a in range(1, m):
        if math.gcd(a, m) != 1:
            continue
        inv = pow(a, -1, m)
        for k in range(1, 10):
            assert pow(a, -k, m) == pow(inv, k, m)
check("C0305-G1", "Negative powers equal powers of modular inverse over varied moduli", True)

old = [json.loads(t) for t in (DATA / "drafts-v1.jsonl").read_text().splitlines()]
new = [json.loads(t) for t in (DATA / "v2.jsonl").read_text().splitlines()]
audit = [json.loads(t) for t in (DATA / "review-v2.jsonl").read_text().splitlines()]
assert len(old) == len(new) == len(audit) == 258
assert [r["group_id"] for r in old] == [r["group_id"] for r in new]
for a, b, c in zip(old, new, audit, strict=True):
    assert all(a[k] == b[k] for k in ("group_id", "source_id", "side"))
    assert a["skill"] == c["original_skill"] and b["skill"] == c["revised_skill"]
    assert (a["skill"] != b["skill"]) == (c["decision"] == "revised")
check("all", "258 IDs/source mappings preserved, audit before/after exactly matches files", True)
report = dict(
    scope=(
        "Targeted exact formula checks plus full artifact integrity. "
        "No benchmark inference or transfer accuracy measured."
    ),
    checks=checks,
    revised_sha256=hashlib.sha256((DATA / "v2.jsonl").read_bytes()).hexdigest(),
)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "formula_checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(
    json.dumps(
        dict(
            checks_passed=len(checks),
            artifact_rows=len(new),
            changed=sum(c["decision"] == "revised" for c in audit),
        )
    )
)
