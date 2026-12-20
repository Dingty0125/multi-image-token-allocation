"""Compare two definitions of neutral weighting using only five linked grades.

Use one fixed visual budget per invocation. No model or nonstandard library is needed.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction as F
import gzip
import json
import math
from pathlib import Path
import sys

BITS=("000","001","100","101","111")
HEADER=("group","request",*BITS)
DATA=Path(__file__).resolve().parent/"data"


def own(stream):
    rows=csv.reader(stream,strict=True)
    if tuple(next(rows,()))!=HEADER:raise ValueError("expected "+",".join(HEADER))
    for n,row in enumerate(rows,2):
        if len(row)!=len(HEADER) or any(not x.strip() or x!=x.strip() for x in row):
            raise ValueError(f"invalid field on row {n}")
        yield (row[0],row[1],tuple(map(F,row[2:])))


def photos():
    from analysis.eight_choices import inputs,sample
    for tag,rows in inputs().items():
        for i,(g,_,x,_) in enumerate(sample(rows,tag,136 if tag=="single" else 0)):
            yield tag+"-"+str(g),str(i),tuple(F(x[int(k,2)]) for k in BITS)


def pages(reader,ratio,grade,root=DATA):
    key={"7B":"npeval7","Smol":"npevals"}[reader]
    def read(name):
        return json.loads(gzip.decompress((root/(name+".json.gz")).read_bytes()))
    preview=read("preview")
    rows=read("neutral_page/"+key)["examples"]
    assert len(rows)==len(preview)==834 and ratio in (7,3) and grade in ("score","exact")
    for (left,right),s in zip(preview,rows,strict=True):
        assert all(math.isfinite(v) and v<=0 for v in (left,right))
        slot=int(right>left)
        assert s["slot"]==slot
        score=s[grade]
        assert len(score)==18 and score[4]==score[13]
        center=4 if ratio==7 else 13
        cols=[center+(1-2*slot)*k for k in (0,1,3,2,4)]
        z=tuple(F(score[j]).limit_denominator(100000) for j in cols)
        assert all(abs(float(v)-score[j])<=2.e-13 for v,j in zip(z,cols))
        yield str(s["group"]),str(s["display"])+"-"+str(s["iteration"]),z


def compare(records,weight,change_anchor):
    rows=list(records)
    if not rows or weight not in ("groups","rows"):raise ValueError("supply records and weights")
    sizes=Counter(g for g,_,_ in rows)
    if len({(g,i) for g,i,_ in rows})!=len(rows):raise ValueError("duplicate group and request")
    all_scores=[F() for _ in BITS]
    kept=all_scores.copy()
    pieces={k:[F(),F(),F()] for k in ("shared","leave","enter")}
    for group,_,z in rows:
        if len(z)!=5 or not all(0<=x<=1 for x in z):raise ValueError("five grades in [0,1] required")
        w=F(100,len(sizes)*sizes[group]) if weight=="groups" else F(1)
        b,m,c,r,o=z
        def overlap(x,upper):
            return w*max(0,min(x,upper)-b)
        for j,x in enumerate(z):
            all_scores[j]+=w*x
            kept[j]+=overlap(x,o)
        if change_anchor:
            # Partition threshold lengths. M and C grades remain the same throughout.
            for name,lo,hi in (("shared",0,min(o,r)),("leave",r,o),("enter",o,r)):
                for j,x in enumerate((1,m,c)):
                    pieces[name][j]+=w*max(0,min(hi,x)-max(b,lo))
    out=dict(records=len(rows),groups=len(sizes),
             unit="equal-group points" if weight=="groups" else "sum over rows",
             all=dict(zip(BITS,all_scores)),kept=dict(zip(BITS,kept)))
    for label,x in (("all_contrasts",all_scores),("kept_contrasts",kept)):
        out[label]={BITS[i]+"-"+BITS[j]:x[i]-x[j] for i,j in ((1,2),(1,3),(3,2))}
        if label=="all_contrasts":out[label]["101-111"]=x[3]-x[4]
    if change_anchor:
        v={k:dict(gain=a,net=m-c) for k,(a,m,c) in pieces.items()}
        for anchor,part in (("111","leave"),("101","enter")):
            v[anchor]={t:v["shared"][t]+v[part][t] for t in ("gain","net")}
        assert v["111"]==dict(gain=kept[4],net=kept[1]-kept[2])
        out["fixed_001_minus_100"]=v
    return out


def main():
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--photos",action="store_true")
    group.add_argument("--pages",choices=("7B","Smol"))
    group.add_argument("--csv",type=Path)
    p.add_argument("--ratio",type=int,choices=(7,3))
    p.add_argument("--exact",action="store_true")
    p.add_argument("--weight",choices=("groups","rows"))
    p.add_argument("--export",action="store_true",help="write the five aligned grades as CSV")
    a=p.parse_args()
    if (a.ratio is not None or a.exact) and not a.pages:p.error("--ratio and --exact apply to pages")
    if a.csv:
        if a.weight is None or a.export:p.error("--csv requires --weight and excludes --export")
        with a.csv.open(encoding="utf-8",newline="") as f:result=compare(own(f),a.weight,True)
    else:
        if a.weight:p.error("bundled weights are fixed")
        data=photos() if a.photos else pages(a.pages,a.ratio or 7,"exact" if a.exact else "score")
        if a.export:
            w=csv.writer(sys.stdout,lineterminator="\n")
            w.writerow(HEADER)
            w.writerows((g,i,*z) for g,i,z in data)
            return
        result=compare(data,"rows" if a.photos else "groups",a.photos)
    print(json.dumps(result,default=str,indent=2))


if __name__=="__main__":
    main()
