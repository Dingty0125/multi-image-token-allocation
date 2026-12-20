"""Compare Hard with X, Z and O on the new photo batch only.

Historical compact comparisons are isolated in compare(), which does not feed
the five paired contrasts. A new run may yield new grades or flags.
"""
from collections import Counter
import gzip
import json
from . import matched_s as design
from . import policy_pairs as paired
from .policy_pairs import D as H, Z, X, O, K, R, B, SIZES, TAGS

ARMS = ("000", "001", "Keep", "Hard", "101", "X", "111", "Z")
CONTRASTS = {"X-Hard": (X, H), "Z-Hard": (Z, H), "Hard-111": (H, O),
             "X-101": (X, R), "X-Keep": (X, K), "Z-111": (Z, O), "X-Z": (X, Z)}
TESTS = (("X-Hard", "all"), ("Z-Hard", "all"), ("Hard-111", "all"),
         ("X-Hard", "gain"), ("Z-Hard", "gain"))
# Identical physical row indices to the matched run. Its 100 rows now implement Hard.
assert design.INDEX == ((4, 14, 7, 16, 15, 6, 8, 5), (4, 12, 1, 10, 11, 2, 0, 3))
REPEATS = tuple(j for j in range(18) if j not in (10,16))


def read(root, earlier=False):
    folder, key = ("matched_s", "mseval7") if earlier else ("hard_photo", "hfeval7")
    data = json.loads(gzip.decompress((root/folder/(key+".json.gz")).read_bytes()))
    assert (data["name"], data["panel"], data["blocks"], data["exchange"]) == (key, "menu", 693, "dev")
    assert len(data["examples"]) == 4220
    return data["examples"]


def rows(items):
    idx = group = swapped = 0
    for tag in TAGS:
        n, size = SIZES[tag]
        for pair in range(n):
            block = items[idx:idx+size]
            swap = block[0]["swapped"]
            assert type(swap) is int and swap in (0, 1)
            swapped += swap
            for j, r in enumerate(block):
                turn, h = divmod(j, size//2)
                assert r["swapped"] == swap
                assert (r["group"], r["display"], r["iteration"]) == (group, turn, h)
                assert type(r["annotated"]) is int and r["annotated"] in (0, 1)
                assert r["annotated"] == 1-block[j^1]["annotated"]
                assert r["annotated"] == 1-block[j^(size//2)]["annotated"]
                assert r["preview"] == block[j^1]["preview"]
                y, flags = design.projection(r)
                yield design.Row(tag, pair, int(r["slot"] != r["annotated"]), y, flags)
            idx += size
            group += 1
    assert idx == len(items) == 4220 and group == 693 and swapped == 346


def compare(current, earlier):
    """Count drift even if preview routing differs. Never import earlier grades."""
    result = {t: Counter() for t in TAGS}
    for now, old, r, s in zip(current, earlier, rows(current), rows(earlier), strict=True):
        assert set(now) == set(old)
        assert all(now[k] == old[k] for k in old if k not in ("primary", "slot", "preview"))
        assert (r.tag, r.pair) == (s.tag, s.pair)
        d = result[r.tag]
        d["requests"] += 1
        d["different_scores"] += int(now["preview"] != old["preview"])
        d["different_slot"] += int(now["slot"] != old["slot"])
        d["different_gains"] += int((r.y[B] < r.y[O]) != (s.y[B] < s.y[O]))
        for k in old["primary"]:
            d["rows_"+k] += sum(now["primary"][k][j] != old["primary"][k][j] for j in REPEATS)
        for j in range(len(ARMS)):
            if j != H:
                d["selected_grades"] += int(r.y[j] != s.y[j])
                d["selected_marks"] += int(r.flags[j] != s.flags[j])
    return {t: dict(c) for t, c in result.items()}


def analyze(root=design.base.ROOT):
    current = read(root)
    records = list(rows(current))
    panels = paired.summarize(records, ARMS, CONTRASTS)
    tests = paired.family(records, panels["evaluation"], CONTRASTS, TESTS)
    return dict(panels=panels, family=tests)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=design.base.ROOT)
    parser.add_argument("--compare-previous", action="store_true", help="check the repeated compact rows instead of estimating effects")
    args = parser.parse_args()
    if args.compare_previous:
        result = compare(read(args.data), read(args.data, earlier=True))
    else:
        result = analyze(args.data)
    print(json.dumps(result, indent=2, sort_keys=True))
