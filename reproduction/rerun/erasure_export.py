"""Export anonymous no-clause scores from the four historical nine-row runs."""
import argparse
import math
import os
from pathlib import Path

from . import onset_history as history
from . import score

FILENAME = "erasure.json.gz"


def collect(work, key, grid, pairs):
    """Store P against each physical item, plus separate tie and cap flags. Q is in grid."""
    source = "photo" if key in score.PHOTO else "cord"
    ids = {u: j for j, u in enumerate(sorted(u for u, _ in pairs))}
    assert len(ids) == len(pairs) == grid["groups"]
    output = []
    for i, (uid, items) in enumerate(pairs):
        labels = ([score.clean(t["label"]) for t in items] if source == "photo"
                  else [score.amount(t["totals"][0]) for t in items])
        assert len(set(labels)) == 2 and not {None, ""}.intersection(labels)
        raw = score.read(score.item(work, key, i))
        assert raw["key"] == uid and raw["uids"] == [v["uid"] for v in items]
        assert len(raw["orders"]) == 2
        group = ids[uid]
        for f, order in enumerate(raw["orders"]):
            assert order["flip"] == f and len(order["cases"]) == 7
            case = order["cases"][4]
            assert case["user"] == raw["orders"][0]["cases"][4]["user"]
            assert all(len(case["user"]) < len(z["user"]) for z in order["cases"][:4])
            # Moving from the first-heavy to second-heavy weight profile at M
            # preserves exactly the same ordered sites, including at B.
            assert order["masks"][3] == order["masks"][4] == order["masks"][5]
            p, q = (case["answers"][k] for k in ("all", "text"))
            assert len(p) == len(q) == 9 and p[::4] == q[::4]
            for x in p + q:
                assert math.isfinite(x["margin"]) and x["margin"] >= 0
                assert 1 <= x["generated"] <= 24 and type(x["capped"]) is bool
                assert not x["capped"] or x["generated"] == 24

            def grades(answers):
                out = [[int(score.score(source, x["pred"], item)["correct"]) for x in answers]
                       for item in items]
                assert all(a + b <= 1 for a, b in zip(*out, strict=True))
                return out

            pg, qg = grades(p), grades(q)
            for j in range(4):
                row = grid["examples"][8*group + 4*f + j]
                assert tuple(row[k] for k in history.KEY) == (group, f, j)
                assert row["bare"] == qg[(j//2) ^ (j%2)]
            output.append(dict(group=group, display=f, whole=pg,
                               cap=[[int(x["capped"]) for x in a] for a in (p, q)],
                               tie=[[int(x["margin"] == 0) for x in a] for a in (p, q)]))
    output.sort(key=lambda r:(r["group"], r["display"]))
    return dict(grid_sha256=history.digest(grid), displays=output)


def generate(work, dest, identical=False):
    if not __debug__:
        raise RuntimeError("enable assertions")
    score.check_modules()
    if dest.resolve() == history.DATA.resolve():
        raise ValueError("use a separate output directory")
    results = {}
    for key in history.REFERENCE:
        src = "photo" if key in score.PHOTO else "cord"
        grid = score.generate(work, key)
        pairs, _, _ = score.inventory(work, src, "eval")
        results[key] = collect(work, key, grid, pairs)
        if identical:
            assert grid == history.read(history.DATA / "grids" / (key + ".json.gz"))
    if identical:
        assert results == history.read(history.DATA / FILENAME)
    score.store_grade(results, dest / FILENAME)
    return sum(len(x["displays"]) for x in results.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--output", type=Path)
    p.add_argument("--require-identical", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    dest = args.output or args.work/"graded"
    n = generate(args.work, dest, args.require_identical)
    print("Exported", n, "ordered displays across readers in", dest)


if __name__ == "__main__":
    main()
