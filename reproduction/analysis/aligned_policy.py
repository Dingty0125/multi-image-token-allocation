"""Post hoc cue sensitivity for the completed matched photo run.

The two inspection passes are fixed. Four requests share one cue. Every
resample includes the original number of pairs from each evaluation panel.
"""
import gzip
import json
from collections import Counter
from . import matched_s as original
from . import policy_pairs as paired
from .policy_pairs import K, R, X, Z, TAGS, SIZES

CONTRASTS = {"X-Keep": (X, K), "X-101": (X, R), "101-Keep": (R, K), "X-Z": (X, Z)}
TESTS = tuple((key, m) for key in ("X-Keep", "X-101", "101-Keep")
              for m in ("all", "gain", "both_wrong"))
assert len(TESTS) == 9


def align(observations, source, rows):
    assert observations["unit"] == "cue" and observations["order"] == "designated positive then partner"
    panels = observations["panels"]
    assert set(panels) == set(TAGS)
    slots = {}
    shift = 0
    for tag in TAGS:
        pairs, size = SIZES[tag]
        assert len(panels[tag]) == pairs
        for g, block in enumerate(panels[tag]):
            assert len(block) == size//4
            for j, (side, codes) in enumerate(block):
                assert type(side) is int and side in (0, 1)
                assert type(codes) is list and len(codes) == 2
                assert all(type(a) is str and len(a) == 2 and set(a) <= set("YNU") for a in codes)
                key = (g+shift, j)
                assert key not in slots
                slots[key] = (tag, g, side, codes == ["YN", "YN"])
        shift += pairs
    assert len(slots) == 1055 and shift == 693
    seen, aligned, other = set(), [], []
    counts = Counter()
    for item, row in zip(source, rows, strict=True):
        j, negative = divmod(item["iteration"], 2)
        turn = item["display"]
        key = (item["group"], j)
        tag, g, owner, both = slots[key]
        assert (row.tag, row.pair) == (tag, g)
        assert turn in (0, 1) and item["annotated"] == owner ^ turn ^ negative
        assert (key, turn, negative) not in seen
        seen.add((key, turn, negative))
        assert original.projection(item) == (row.y, row.flags)
        assert (item["slot"] != item["annotated"]) == bool(row.error)
        (aligned if both else other).append(row)
        counts[key] += 1
    assert all(counts[k] == 4 for k in slots) and len(seen) == 4220
    return aligned, other


def analyze(root=original.base.ROOT):
    obs = json.loads((root/"visibility/observations.json").read_bytes())
    raw = json.loads(gzip.decompress((root/"matched_s/mseval7.json.gz").read_bytes()))
    rows, _, _ = original.records(root)
    a, b = align(obs, raw["examples"], rows)
    result = {}
    for key, subset in (("aligned", a), ("remaining", b), ("full", rows)):
        result[key] = paired.summarize(subset, original.ARMS, CONTRASTS)
        for item in result[key].values():
            assert item["n"]["all"] % 4 == 0
            item["cues"] = item["n"]["all"]//4
    for tag in result["full"]:
        u, v, w = [result[k][tag] for k in ("aligned", "remaining", "full")]
        for k in ("preview_errors", "cues", "marked"):
            assert u[k] + v[k] == w[k]
        for m in paired.MASKS:
            assert u["n"][m]+v["n"][m] == w["n"][m]
            for arm in original.ARMS:
                assert u["hits"][arm][m]+v["hits"][arm][m] == w["hits"][arm][m]
            for term in CONTRASTS:
                for k, x in w["contrasts"][term][m].items():
                    assert u["contrasts"][term][m][k]+v["contrasts"][term][m][k] == x
    return dict(panels=result, family=paired.family(a, result["aligned"]["evaluation"], CONTRASTS, TESTS))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(analyze(), indent=2, sort_keys=True))
