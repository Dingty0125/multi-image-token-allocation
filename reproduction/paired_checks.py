"""Fixed-record sensitivity checks on two paired photo panels and two document readers."""
import argparse
from collections import defaultdict
import gzip
import json

from analysis.photo_complements import ROOT, SETS, group, selected, collapse
from onset_example import photos,pages
from movement_bounds import summarize,bounds


def questions(rows):
    """Require a separate gain in each order for exactly the same clause."""
    pairs=defaultdict(dict)
    for row in rows:
        r=pairs[(row["group"],row["iteration"])]
        assert row["display"] not in r
        r[row["display"]]=selected(row,"primary")[0]
    result=[0]*5
    for r in pairs.values():
        assert set(r)=={0,1}
        if all(b==0 and o==1 for b,o,*_ in r.values()):
            result[0]+=1
            for j in range(4):
                result[j+1]+=min(v[j+2] for v in r.values())
    return result


def switches(blocks):
    """A direct transition changes both controls. A lost gain counts as no switch."""
    observed=[0,0]
    low=[0,0]
    high=[0,0]
    patterns=((0,1,0,1,1,0),(0,1,1,0,0,1))
    for block in blocks:
        bits,options=collapse(block)
        for j,p in enumerate(patterns):
            observed[j]+=bits==p
            low[j]+=all(q==p for q in options)
            high[j]+=any(q==p for q in options)
    return [[v,a,b] for v,a,b in zip(observed,low,high,strict=True)]


def distinct(rows,sizes):
    """Use the count of distinct nonempty normalized answers on A, B and their union."""
    use=set()
    for i,(x,y,u) in enumerate(sizes):
        assert 0<x<=10 and 0<y<=10 and max(x,y)<=u<=x+y
        if x+y==u:use.add(i)
    assert {row["group"] for row in rows}==set(range(len(sizes)))
    subset=[selected(r,"primary")[0] for r in rows if r["group"] in use]
    gains=[v for v in subset if v[0]==0 and v[1]==1]
    return [len(use),len(subset),len(gains),*(sum(z[j]-z[j+1] for z in gains) for j in (2,4))]


def half(p,q):
    """Check which side of one half is forced without using cross-start controls together."""
    short=bounds(summarize(p),summarize(q))
    long=bounds(summarize(p,True),summarize(q,True))
    g=short["gain"]
    assert g>0 and g==long["gain"]
    def verdict(pair):
        lo,hi=pair
        assert 0<=lo<=hi<=g
        sign="above" if 2*lo>g else "below" if 2*hi<g else "undecided"
        return [sign,float(100*lo/g),float(100*hi/g)]
    return dict(grouped_two=verdict(short["grouped"]["two"]),
                pooled_four=verdict(long["pooled"]["four"]))


def compute():
    sizes=json.loads((ROOT/"photo_match"/"answer_sizes.json").read_bytes())
    out={}
    for name,(title,n,cues) in SETS.items():
        rows=json.loads(gzip.decompress((ROOT/"photo_match"/(name+".json.gz")).read_bytes()))["examples"]
        blocks=group(rows,n,cues,"primary",True)
        out[title]=dict(separate=questions(rows),both=switches(blocks.values()),
                        disjoint=distinct(rows,sizes[title]),half=half(*photos(title)))
    for reader in ("7B","Smol"):
        out[reader]=dict(half=half(*pages(reader)))
    return out


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(compute(),indent=2,allow_nan=False))
