"""Direct contingency counts for both paths on the ordinary prefix, from physical rows."""
from collections import Counter
from itertools import product
from pathlib import Path
import argparse
import json
from .ordinary_suffix import read, rows

# In this file the order is O, mask on O, boost on O, Z, Hard, 101, X, B.
# Compute physical rows explicitly and use the shared reader only as a check.
POLICY = ("O", "D", "U", "Z", "Hard", "101", "X", "B")
INDICES = ((8,14,7,5,16,15,6,4), (0,12,1,3,10,11,2,4))


def group(records):
    hist = Counter()
    fixed = Counter()
    for cell in records:
        o, mask, boost, z, hard, balanced, x, base = cell
        v = (z - mask) - (boost - o)
        assert v == (z - boost) - (mask - o) and -2 <= v <= 2
        hist[v] += 1
        fixed["B"] += base
        for a, b, name in ((mask,z,"D-Z"), (boost,z,"U-Z"), (balanced,z,"101-Z"), (x,z,"X-Z")):
            fixed[name + "." + str(a) + str(b)] += 1
    assert sum(hist.values()) == len(records)
    counts = [hist[k] for k in range(-2,3)]
    result = dict(n=len(records), base=fixed["B"], interaction_counts=counts,
                  interaction_net=sum(k*hist[k] for k in range(-2,3)))
    for key in ("D-Z","U-Z","101-Z","X-Z"):
        values = [fixed[key+"."+a+b] for a,b in product("01",repeat=2)]
        assert sum(values) == len(records)
        result[key] = values
    result["all_patterns"] = dict(sorted(Counter("".join(map(str,v)) for v in records).items()))
    return result


def analyze(src):
    items = read(src)
    tagged = []
    for item, check in zip(items, rows(items), strict=True):
        negative = item["iteration"] % 2
        a, b = item["preview"]
        index = int(a > b if negative else a < b)
        assert index == item["slot"]
        cell = tuple(item["primary"]["score"][j] for j in INDICES[index])
        assert cell == tuple(check.y[j] for j in (6,1,7,2,3,4,5,0))
        if item["group"] >= 136:
            assert check.tag != "familiar"
            tagged.append(cell)
    assert len(tagged) == 3132
    gained = [v for v in tagged if v[0] == 0 and v[4] == 1]
    return {"policy_order":POLICY, "joint_order":["00","01","10","11"],
            "interaction_order":[-2,-1,0,1,2], "all":group(tagged), "E":group(gained)}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1]/"data")
    print(json.dumps(analyze(parser.parse_args().data), indent=2, sort_keys=True))
