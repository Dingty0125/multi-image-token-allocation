"""Split the signed change by record identity as well as by credit threshold."""
from collections import defaultdict
from math import fsum
import json
from . import portable_panels as source

PARTS=("low_only","high_only","disjoint","overlap","neither")
VALUES=("S","E","low_only","high_only","disjoint","overlap","once","twice","total")


def partition(low,high):
    """Return class, common-threshold change and unmatched-threshold change."""
    assert all(0<=z<=1 for row in (low,high) for z in row)
    b,m,c,o=low
    d,r,s,u=high
    def signed(a,y,z,t):
        return max(min(y,t)-a,0.)-max(min(z,t)-a,0.)
    delta=signed(d,r,s,u)-signed(b,m,c,o)
    left=max(b,d)
    right=min(o,u)
    shared=signed(left,r,s,right)-signed(left,m,c,right)
    if b<o and d<u:
        tag="overlap" if left<right else "disjoint"
    elif b<o:
        tag="low_only"
    elif d<u:
        tag="high_only"
    else:
        tag="neither"
    if tag!="overlap":
        assert shared==0
    if tag=="neither":
        assert delta==0
    return tag,shared,delta-shared


def class_scores(records):
    by_group=defaultdict(list)
    n=dict.fromkeys(PARTS,0)
    for group,low,high in records:
        tag,s,e=partition(low,high)
        n[tag]+=1
        by_group[group].append((tag,s,e))
    def avg(fn):
        return fsum(fsum(fn(*r) for r in g)/len(g) for g in by_group.values())/len(by_group)
    row=dict(S=avg(lambda k,s,e:s),E=avg(lambda k,s,e:e))
    for part in PARTS[:-1]:
        row[part]=avg(lambda k,s,e:e if k==part else 0.)
    row["once"]=row["low_only"]+row["high_only"]
    row["twice"]=row["S"]+row["overlap"]+row["disjoint"]
    row["total"]=avg(lambda k,s,e:s+e)
    assert abs(row["once"]+row["twice"]-row["total"])<1e-12
    assert abs(row["S"]+row["E"]-row["total"])<1e-12
    return dict(groups=len(by_group),rows=sum(n.values()),counts=n,estimate=row)


def rows(data,field,mode):
    reader=iter(source.yield_rows(data,field,mode))
    for left,right in zip(reader,reader,strict=True):
        assert left[:2]==right[:2] and left[2]==192 and right[2]==768
        yield left[0],left[3:],right[3:]


def study():
    result={}
    for name in ("kdeval3","kdeval7"):
        data=source.rates.read(source.rates.DATA/(name+".json.gz"))
        for mode in ("fixed","native"):
            for field in ("score","exact"):
                t=class_scores(rows(data,field,mode))
                assert (t["rows"],t["groups"])==(834,173)
                if field=="exact":
                    assert t["counts"]["disjoint"]==0 and t["estimate"]["overlap"]==0
                result[name+"."+mode+"."+field]=t
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(study(),indent=2,allow_nan=False))
