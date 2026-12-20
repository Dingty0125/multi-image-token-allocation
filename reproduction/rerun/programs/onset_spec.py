"""Fixed row order, interventions and time accounting for the matched onset study."""
from math import ceil, isfinite, log

SPECS = ((96, 384), (96, 96), (384, 384))
DIRECTIONS = (0, 1)
NAMES = tuple(o + f + "." + a for f in "RX" for o in "QP" for a in "BMCO")
BLOCKS = 186
CALIBRATION = 900
BUDGET = 14400
RESERVE = 2400
MAX_MB = 23000
CAP = 24
SEED = 261398
DRAWS = 100000


def rows(k, total, d):
    """Weights are sums in display order. Row number is also the cache index."""
    assert (k, total) in SPECS and d in DIRECTIONS
    result = []
    for j, name in enumerate(NAMES):
        onset, feature, _, arm = name
        position = (2 if feature == "X" else 0) + int(arm in "CO")
        p = 7 * total // 8 if arm in "MO" else total // 2
        m = [p, total - p][::1 - 2*d]
        a = 7 * k // 8 if arm in "CO" else k // 2
        sizes = [a, k - a][::1 - 2*d]
        before = m if onset == "P" else sizes
        result.append(dict(name=name, index=position, counts=sizes,
                           prefix=[j, *before], suffix=[j, *m]))
    assert len(result) == len(set(NAMES)) == 16
    return result


def configuration():
    return [dict(k=k, total=t, slot=d, rows=rows(k, t, d))
            for k, t in SPECS for d in DIRECTIONS]


def check_layout(plan, description):
    k, d = plan["k"], plan["d"]
    assert (k, description["total"]) in SPECS and (k, d) == (description["k"], description["slot"])
    assert description["rows"] == rows(k, description["total"], d)
    physical = plan["physical"][:4]
    assert [z["name"] for z in physical] == ["U", "V", "copyU", "copyV"]
    unique = set(physical[0]["keep"]) & set(physical[1]["keep"])
    assert sorted(unique) == plan["core"] and len(unique) == 5*k//8
    batch = []
    for row in description["rows"]:
        layout = physical[row["index"]]
        ids, src = layout["keep"], layout["values"]
        assert len(src) == len(ids) == k and sorted(set(ids)) == ids
        assert 0 <= ids[0] < ids[-1] < 768
        assert [sum(v//384 == j for v in ids) for j in DIRECTIONS] == row["counts"]
        copied = row["name"][1] == "X"
        if copied:
            assert ids == physical[row["index"]-2]["keep"]
            outside = [i for i in ids if i not in unique]
            assert len(outside) == 3*k//8
            side = outside[0]//384
            assert all(i//384 == side for i in outside)
            donors = sorted(i for i in unique if i//384 == side)
            intended = [donors[(2*j+1)*len(donors)//(2*len(outside))] for j in range(len(outside))]
            assert [v for i, v in zip(ids, src, strict=True) if i not in unique] == intended
        for i, value in zip(ids, src, strict=True):
            assert i//384 == value//384
            if not copied or i in unique:
                assert value == i
            else:
                assert value in unique and i != value
        assert all(isfinite(log(amount/n)) for act in ("prefix", "suffix")
                   for n, amount in zip(row["counts"], row[act][1:], strict=True))
        batch.append(layout)
    return batch


def duplicate_pairs(k, total):
    assert (k, total) in SPECS
    return [(a, a+4) for a in (0, 3, 8, 11)] if total == k else []


def project(dev):
    wall, normal, extra = dev["wall"], dev["normal"], dev["extra"]
    assert 0 < normal and 0 < extra and normal+extra <= wall <= CALIBRATION
    assert 0 < dev["peak_MB"] < MAX_MB
    # Charge even startup overhead measured within a rounded wall second.
    rest = ceil(120 + 1.25*(wall-extra-normal + BLOCKS*normal))
    return dict(calibration=wall, projected=rest, reserve=RESERVE, budget=BUDGET,
                fits=wall+rest+RESERVE <= BUDGET, allocation=BUDGET-RESERVE-wall)
