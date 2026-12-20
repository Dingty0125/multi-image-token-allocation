"""Rebuild the four 288-site grids and their extra P and Q grade flags after inference."""
from pathlib import Path
import argparse
import math
import os

from . import onset_history as replay
from . import score as data


def supplement(work, key, grid):
    src = "photo" if key in data.PHOTO else "cord"
    pairs, _, _ = data.inventory(work, src, "eval")
    indices = {x:j for j,x in enumerate(sorted(k for k,v in pairs))}
    assert len(indices) == len(pairs) == grid["groups"]
    additions = []
    for i, (uid, items) in enumerate(pairs):
        raw = data.read(data.item(work, key, i))
        assert raw["key"] == uid and len(raw["orders"]) == 2
        for display, frame in enumerate(raw["orders"]):
            assert frame["flip"] == display and len(frame["cases"]) == 7
            for prompt, case in enumerate(frame["cases"][:4]):
                group = indices[uid]
                row = grid["examples"][8*group + 4*display + prompt]
                assert tuple(row[f] for f in replay.KEY) == (group, display, prompt)
                reference = items[(prompt//2) ^ (prompt%2)]
                q, p = (case["answers"][k] for k in ("text", "all"))
                assert len(q) == len(p) == 9 and q[::4] == p[::4]
                for answer in p+q:
                    assert math.isfinite(answer["margin"]) and answer["margin"] >= 0
                    assert 1 <= answer["generated"] <= 24
                    assert type(answer["capped"]) is bool
                    assert not answer["capped"] or answer["generated"] == 24
                marked = [data.score(src, x["pred"], reference) for x in p]
                assert [int(m["correct"]) for m in marked] == row["whole_prefix"]
                additions.append(dict(group=group, display=display, iteration=prompt,
                    whole_exact=[int(m["strict"]) for m in marked],
                    whole_cap=[int(x["capped"]) for x in p],
                    whole_tie=[int(x["margin"]==0) for x in p],
                    tie=[int(x["margin"]==0) for x in q]))
    additions.sort(key=lambda r:tuple(r[k] for k in replay.KEY))
    assert len(additions) == len(grid["examples"]) == len(pairs)*8
    return dict(grid_sha256=replay.digest(grid), examples=additions)


def generate(work, dest, identical=False):
    if not __debug__:
        raise RuntimeError("enable assertions")
    data.check_modules()
    if dest.resolve() == replay.DATA.resolve():
        raise ValueError("use a separate output directory")
    panels = {}
    for name in replay.REFERENCE:
        grid = data.generate(work, name)
        panels[name] = supplement(work, name, grid)
        if identical:
            assert grid == replay.read(replay.DATA / "grids" / (name+".json.gz")), name
        data.store_grade(grid, dest / "grids" / (name+".json.gz"))
    if identical:
        assert panels == replay.read(replay.DATA / replay.SUPPLEMENT)
    data.store_grade(panels, dest / replay.SUPPLEMENT)
    return sum(len(x["examples"]) for x in panels.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--output", type=Path, help="defaults to the graded folder under work")
    p.add_argument("--require-identical", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    dest = args.output or args.work/"graded"
    n = generate(args.work,dest,args.require_identical)
    print("Exported",n,"request records across readers in",dest)


if __name__ == "__main__":
    main()
