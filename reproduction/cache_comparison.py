"""Recompute Table 1 and the two introductory examples without third-party packages."""
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import json
from math import isfinite
from pathlib import Path

from analysis import ordinary_suffix as photo

DATA = Path(__file__).resolve().parent / "data"
NAMES = ("O", "Mask", "Boost", "Both (Z)", "Hard")


def photos(root):
    raw = photo.read(root)
    examples = defaultdict(list)
    rows = []
    for x, row in zip(raw, photo.rows(raw), strict=True):
        if row.tag not in photo.PANELS:
            continue
        grades = tuple(row.y[i] for i in (photo.O, photo.D, photo.U, photo.Z, photo.H))
        rows.append((1, grades))
        if x["group"] in (199, 235):
            assert row.tag == "single" and not row.error
            assert not any(row.flags[i] for i in (photo.O, photo.H, photo.Z))
            examples[x["group"]].append((grades[0], grades[-1], grades[-2]))
    assert len(rows) == 3132 and set(examples) == {199, 235}
    assert all(len(group) == 4 for group in examples.values())
    return rows, examples


def pages(root):
    def read(name):
        return json.loads(gzip.decompress((root / name).read_bytes()), object_pairs_hook=photo.unique)

    prior = read("preview.json.gz")
    records = read("decomposed_page/dceval7.json.gz")["examples"]
    sizes = Counter(x["group"] for x in records)
    assert len(records) == 834 and len(sizes) == 173
    rows = []
    for scores, x in zip(prior, records, strict=True):
        assert len(scores) == 2 and all(isfinite(v) for v in scores)
        # Choose the reading from the preview before inspecting any answer grade.
        slot = int(scores[1] > scores[0])
        assert slot == x["slot"]
        index = ((8, 13, 7, 5, 16), (0, 4, 2, 3, 10))[slot]
        y = x["score"]
        assert len(y) == 18 and y[0] == y[9] and y[8] == y[17]
        grades = tuple(Fraction(y[i]).limit_denominator(100000) for i in index)
        assert all(0 <= v <= 1 and abs(float(v) - y[i]) < 2e-13
                   for i, v in zip(index, grades, strict=True))
        rows.append((Fraction(100, len(sizes) * sizes[x["group"]]), grades))
    assert sum(w for w, _ in rows) == 100
    return rows


def compare(rows):
    out = []
    for i in range(len(NAMES)):
        gain = loss = shared = 0
        for weight, grades in rows:
            base, candidate, hard = grades[0], grades[i], grades[-1]
            gain += weight * max(0, candidate - base)
            loss += weight * max(0, base - candidate)
            shared += weight * max(0, min(hard, candidate) - base)
        assert 0 <= shared <= gain
        out.append((gain, loss, shared))
    return out


def table(root=DATA):
    rows, examples = photos(root)
    left, right = compare(rows), compare(pages(root))
    result = ["Rule       Photo gain  Loss   Shared   Page gain    Loss   Shared"]
    for rule, (g, l, j), (p, q, r) in zip(NAMES, left, right, strict=True):
        result.append(f"{rule:<10} {g:10d} {l:5d} {j:8d} {float(p):11.3f} {float(q):7.3f} {float(r):8.3f}")
    result.extend(["", "Share of Hard's gains, computed before rounding"])
    for rule, a, b in zip(NAMES[1:4], left[1:4], right[1:4], strict=True):
        result.append(f"{rule:<10} photos {float(a[2]/left[-1][0]):.2%}   pages {float(b[2]/right[-1][0]):.2%}")
    result.extend(["", "Selected illustration. Each digit marks a hit in export order."])
    for group, triples in sorted(examples.items()):
        o, h, z = ("".join(map(str, column)) for column in zip(*triples, strict=True))
        result.append(f"{group}   O {o}   Hard {h}   Z {z}")
    return "\n".join(result)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(table())

