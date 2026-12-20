"""Decompose each signed score difference into positive and negative parts.

These are parts of a difference in conditional expectations. They do not
assume any joint random draw across the two policies.
"""
import argparse
import json
from pathlib import Path


def summarize(source, results, methods):
    points = list(methods.rows(source))
    out = {}
    w = methods.W
    for subset, info in results["panels"].items():
        rr = [r for r in points if (r.panel!="familiar" if subset=="evaluation" else r.panel==subset)]
        assert len(rr)==info["n"]
        signed = [methods.terms(r.y,r.mix) for r in rr]
        split = {}
        for j, name in enumerate(methods.KEYS):
            v = [x[j] for x in signed]
            up = sum(x for x in v if x>0)
            down = -sum(x for x in v if x<0)
            net = up-down
            assert net==info["contrast_units"][j]
            entry = info["readings"]
            if name.startswith("majority."):
                policy = name.split(".")[1]
                assert net==2*entry[policy]["shared"]-info["E"]*w
            else:
                pair, where = name.split(".")
                a,b = pair.split("-")
                k = "hits" if where=="all" else "shared"
                assert net==entry[a][k]-entry[b][k]
                if where=="E":
                    assert all(t==0 for t,r in zip(v,rr,strict=True) if not r.error_fixed)
            if subset=="evaluation":
                assert net==results["tests"][name]["point"]
            split[name]=dict(positive=up,negative=down,net=net,
                             counts=[sum(x>0 for x in v),sum(x<0 for x in v),v.count(0)])
        out[subset]=split
    return dict(unit=w,panels=out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("result",type=Path)
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    from . import matched_dose as methods
    result=json.loads(args.result.read_bytes(),object_pairs_hook=methods.unique)
    print(json.dumps(summarize(methods.read(args.data),result,methods),sort_keys=True,indent=2))


if __name__=="__main__":
    main()
