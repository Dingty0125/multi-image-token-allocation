"""Check both realizations of the sharp partial-row envelope."""

from fractions import Fraction as F
import json

from partial_schedule import CELLS, bracket, evaluate, score, visible
from .onset_order import classifier, response


def replay(k, s, rho, protect):
    # One vector for the partial rows in the first image. The sign change
    # across the middle is reversed for M. No masked key is attended to.
    a = F(s, k)
    delta = a * rho * ((k > s) - (k < s))
    early, late = a + delta, a - delta
    keys = [early] * (k // 2) + [a] * (k % 2) + [late] * (k // 2)
    assert len(keys) == k and sum(keys) == s
    assert 0 < a * (1 - rho) <= min(keys) <= max(keys) <= a * (1 + rho)
    averages = []
    for j in range(1, k + 1):
        row = keys if protect < j < k else [a] * k
        r = sum(row[:j])
        assert r == visible(k, s, j, rho, protect)
        assert r + sum(row[j:]) == s
        # A second realization uses the same multiplier for every visible key.
        assert abs(r / j - a) <= rho * a
        if j < k:
            assert abs((s - r) / (k - j) - a) <= rho * a
        if k != s and rho <= F(4, 100):
            assert (r / j - 1) * (a - 1) > 0
        averages.append(1 / (1 + r))
    # In the second layer, all other values are zero and the denominator
    # is K+5. The readout multiplies by K+5 and subtracts theta.
    value = sum(a * x for x in averages)
    assert value == score(k, s, rho, protect)
    return value


def scale_checks():
    rows = []
    initial = {}
    for n in (1, 2, 4, 8, 16, 32, 64):
        u, v = 4 * n, 7 * n
        slope, bias = classifier(u, v)
        for c in (4, 7):
            s = c * n
            left, right = (response(k, s, "P") for k in (u, v))
            gap = right - left
            if n == 1:
                initial[c] = gap
            assert 0 < initial[c] <= gap < F(c, 4)
            assert slope * s + bias == (right + left) / 2
            k = v if c == 4 else u
            for rho in (F(1, 100), F(1, 2)):
                x = response(k, s, "P")
                change = (x - score(k, s, rho)) * (1 if c == 4 else -1)
                assert sum(rho / (6 * j) for j in range(2, k // 2 + 1)) <= change
                assert change <= sum(2 * rho / j for j in range(1, k + 1))
            rows.append({"n": n, "c": c, "gap": float(gap)})
    return rows


def analyze():
    slots = []
    for protect in (0, 1):
        table = []
        for percent, pattern in zip((0, 2, 3, 4), ("0011", "0011", "0001", "0101"), strict=True):
            rho = F(percent, 100)
            item = evaluate(rho, protect)
            assert item["P"] == pattern and item["Q"] == "0101"
            for name, (k, s) in CELLS.items():
                value = replay(k, s, rho, protect)
                if name in ("B", "O") or percent == 0:
                    assert value == response(k, s, "P")
                assert float(value - F(33, 8) - F(s, 288)) == item["P_margins"][name]
            table.append(item)
        roots = {name: bracket(name, protect) for name in ("C", "M")}
        assert roots["C"][1] < 30000 < roots["M"][0] < roots["M"][1] < 40000
        slots.append(dict(protect=protect, table=table, zero_brackets_millionths=roots))
    return dict(order="BMCO", size=288, threshold="33/8+s/288", cases=slots,
                midpoint_designs=scale_checks())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(analyze(), sort_keys=True, indent=2))
