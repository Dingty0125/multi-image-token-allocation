"""Which reader's corrections should survive? A post hoc photo comparison.

Run python -BS -m analysis.reference_choice from the reproduction directory.
Only the Hard photo batch is used. Each request receives one vote.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
import json

from .hard_photo import ARMS, TAGS, B, O, X, K, R, H, rows, read
from .policy_pairs import mass_band


def terms(b, o, x, k, r):
    """Keep minus 101 on O's gains, X's gains and their paired change."""
    d = (1-b)*(k-r)
    return d*o, d*x, d*(x-o)


def compare(records):
    groups = ("both", "O_only", "X_only", "neither")
    cells = {name:[0, 0, 0] for name in groups}
    panels = TAGS[1:]
    pair_totals = [defaultdict(Counter) for _ in range(3)]
    hits, kept = Counter(), Counter()
    extrema = [[0, 0] for _ in range(3)]
    columns = (B, O, X, K, R)
    for row in records:
        if row.tag not in panels:
            assert row.tag == "familiar"
            continue
        b, o, x, k, r = values = tuple(row.y[i] for i in columns)
        for arm, answer in zip(ARMS, row.y, strict=True):
            hits[arm] += answer
            kept[arm] += (1-b)*o*answer
        if not b:
            cell = cells[groups[3-2*o-x]]
            cell[0] += 1
            cell[1] += k
            cell[2] += r
        options = [(0, 1) if row.flags[i] else (row.y[i],) for i in columns]
        feasible = [terms(*z) for z in product(*options)]
        for j, observed in enumerate(terms(*values)):
            # Zero contributions must also enter each draw population.
            pair_totals[j][row.tag][row.pair] += observed
            extrema[j][0] += min(v[j] for v in feasible)
            extrema[j][1] += max(v[j] for v in feasible)
    estimates = {}
    for j, name in enumerate(("O", "X", "change")):
        hist = [Counter(pair_totals[j][t].values()) for t in panels]
        assert [sum(h.values()) for h in hist] == [157, 226, 174]
        center = sum(sum(c.values()) for c in pair_totals[j].values())
        lo, hi = extrema[j]
        z = mass_band(hist, dict(net=center, low=lo, high=hi), 60)
        radius = z["radius"]
        estimates[name] = dict(delta=center, band=[center-radius, center+radius],
                               regrade=[lo, hi], radius=radius, histograms=z["histograms"])
    assert estimates["change"]["delta"] == estimates["X"]["delta"]-estimates["O"]["delta"]

    # Each score line is hits + (w-1)*kept, protecting O's gains over B.
    # Check both endpoints of the finite segment and all slopes thereafter.
    a, b = ARMS[H], ARMS[O]
    assert hits[a] > hits[b] and kept[b] > kept[a]
    switch = Fraction(hits[a]-hits[b], kept[b]-kept[a])
    at_switch = hits[a]+switch*kept[a]
    for arm in ARMS:
        assert (hits[arm] == hits[a] if arm == a else hits[arm] < hits[a])
        tie = hits[arm]+switch*kept[arm]
        assert (tie == at_switch if arm in (a,b) else tie < at_switch)
        assert kept[arm] <= kept[b]
    return dict(cells=cells, tests=estimates,
                lines={arm:[hits[arm], kept[arm]] for arm in ARMS},
                crossover=str(1+switch))


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    data = read(Path(__file__).resolve().parents[1]/"data")
    print(json.dumps(compare(rows(data)), indent=2))


if __name__ == "__main__":
    main()
