"""Exact sensitivity of the constant-feature reader at the 288-site design.

Use plain Python 3.10 or newer. No model, data or external libraries. The
multiplier bounds are relative to uniform division before causal masking.
A protected initial segment keeps its entire rows at the original values.
"""

import argparse
from fractions import Fraction as F
import json

CELLS = {"B": (144, 144), "M": (144, 252),
         "C": (252, 144), "O": (252, 252)}


def validate(rho, protect):
    if not isinstance(rho, (int, F)) or not 0 <= rho < 1:
        raise ValueError("rho must be a rational number in [0,1)")
    if not isinstance(protect, int) or protect < 0:
        raise ValueError("protect must be a nonnegative integer")


def visible(k, s, j, rho, protect=0):
    """Visible nominal mass for the simultaneous adverse endpoints."""
    validate(rho, protect)
    if not (type(k) is type(s) is type(j) is int and 1 <= j <= k and s > 0):
        raise ValueError("expected positive integers with j <= k")
    sign = (k > s) - (k < s)
    extra = sign * rho * min(j, k - j) if j > protect else 0
    return F(s, k) * (j + extra)


def score(k, s, rho, protect=0):
    """P score on the F scale, before subtracting any threshold."""
    validate(rho, protect)
    if not (type(k) is type(s) is int and k > 0 and s > 0):
        raise ValueError("counts and sums must be positive integers")
    return F(s, k) * sum(1 / (1 + visible(k, s, j, rho, protect))
                         for j in range(1, k + 1))


def residual(cell, rho, protect=0):
    k, s = CELLS[cell]
    return score(k, s, rho, protect) - (F(33, 8) + F(s, 288))


def suffix_only():
    """Q always retains the unit prefix. Evaluate its bits independently."""
    def passed(k, s):
        total = sum(F(1, j + 1) for j in range(1, k + 1))
        return F(s, k) * total > F(33, 8) + F(s, 288)
    return "".join("1" if passed(k, s) else "0" for k, s in CELLS.values())


def evaluate(rho, protect=0):
    """One policy for B, M, C, O. Only the returned decimals are rounded."""
    margins = {cell: residual(cell, rho, protect) for cell in CELLS}
    bits = "".join("1" if x > 0 else "0" for x in margins.values())
    return dict(rho=str(rho), protect=protect, P=bits, Q=suffix_only(),
                P_margins={cell: float(x) for cell, x in margins.items()})


def bracket(cell, protect=0):
    """Adjacent millionths enclosing the zero. Certify strict endpoints."""
    if cell not in ("C", "M") or protect not in (0, 1):
        raise ValueError("the bracket check covers M, C and protect=0 or 1")
    sign = 1 if cell == "C" else -1
    scale = 10**6

    def oriented(num):
        return sign * residual(cell, F(num, scale), protect)

    low, high = 0, scale // 2
    if not oriented(low) > 0 > oriented(high):
        raise ArithmeticError("root not strictly bracketed")
    while high - low > 1:
        mid = (low + high) // 2
        if oriented(mid) > 0:
            low = mid
        else:
            high = mid
    if not oriented(low) > 0 > oriented(high):
        raise ArithmeticError("root at an endpoint")
    return [low, high]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rho", type=str, default="1/25",
                        help="relative perturbation as a rational number, e.g. 0.04")
    parser.add_argument("--protect", type=int, choices=(0, 1), default=0,
                        help="also leave the first partial row intact when 1")
    args = parser.parse_args()
    try:
        result = evaluate(F(args.rho), args.protect)
    except (ValueError, ZeroDivisionError) as err:
        parser.error(str(err))
    result["zero_brackets_millionths"] = {
        key: bracket(key, args.protect) for key in ("C", "M")}
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
