"""How much movement is required by each release of the paired gains?"""
import argparse
from collections import Counter
from fractions import Fraction as F
import gzip
import json
from pathlib import Path
import math

from movement_bounds import bounds,grade,summarize
from onset_example import compare,pages,photos

ROOT=Path(__file__).resolve().parents[1]/"data"
HISTORICAL=("mheval3","mheval7","mceval3","mceval7")
LIBRARY=HISTORICAL+("poeval7","poevals","poeval7-exact","poevals-exact","fmseen7","fmnew7")


def previous(root,key):
    raw=json.loads(gzip.decompress((root/"grids"/(key+".json.gz")).read_bytes()))
    assert raw["name"]==key
    p=[];q=[]
    for row in raw["examples"]:
        group=str(row["group"])
        uid="-".join([group,str(row["display"]),str(row["iteration"])])
        who=row["slot"]
        assert who in (0,1)
        chosen=(4,3,1,0) if who else (4,5,7,8)
        for where,field in ((p,"whole_prefix"),(q,"score")):
            v=row[field]
            assert len(v)==9 and set(v)<={0,1}
            where.append((group,uid,288,*(v[i] for i in chosen)))
    assert len(p)==len(q)==(1088 if key[1]=="h" else 288)
    return p,q


def grids(root,key):
    if key in HISTORICAL:return previous(root,key)
    if key.startswith("poeval"):
        return pages("7B" if key.startswith("poeval7") else "Smol",key.endswith("exact"),root)
    return photos({"fmseen7":"familiar","fmnew7":"single"}[key],root=root)


def paired(p,q):
    """Independently integrate changes via the union of two intervals of disagreement."""
    qmap={r[1]:r for r in q}
    assert len(p)==len(q)==len(qmap)
    moving=Counter()
    gains=Counter()
    for row in p:
        group,uid,width,*values=row
        other=qmap.pop(uid)
        # Quotas and anchor grades must agree numerically even across different CSV spellings.
        assert group==other[0] and int(width)==int(other[2])
        assert all(F(str(row[i]))==F(str(other[i])) for i in (3,6))
        g,a,c,_=grade(values)
        h,b,d,_=grade(other[3:])
        assert g==h
        if g:gains[group]+=1
        left,right=sorted([a,b])
        low,high=sorted([c,d])
        ov=max(0,min(right,high)-max(left,low))
        moving[group]+=right-left+high-low-ov
    assert not qmap
    return moving,gains


def restricted(eligible,gains,moving,p,q):
    # Excluded groups have zero contribution and their original place in the denominator.
    def restrict(packet):
        def subset(group,row):
            if gains[group]>=eligible:return row
            return {k:(v if k=="size" else "0") for k,v in row.items()}
        return {**packet,"groups":{k:subset(k,x) for k,x in packet["groups"].items()}}
    report=bounds(restrict(p),restrict(q))
    keep=[g for g in p["groups"] if gains[g]>=eligible]
    observed=sum((F(100,len(p["groups"])*p["groups"][k]["size"])*moving[k] for k in keep),F(0))
    assert 0<=observed<=report["gain"]
    for kind in ("two","four"):
        lo,hi=report["grouped"][kind]
        assert lo<=observed<=hi
    ratio={kind:(float(100*report["grouped"][kind][0]/observed) if observed else None)
           for kind in ("two","four")}
    return dict(groups=len(keep),rows=sum(gains[k] for k in keep),total_groups=report["groups"],
                total_rows=report["records"],gain=float(report["gain"]),moved=float(observed),
                pooled={k:list(map(float,v)) for k,v in report["pooled"].items()},
                grouped={k:list(map(float,v)) for k,v in report["grouped"].items()},percent=ratio)


def panel(p,q):
    standard=compare(p,q)
    left=summarize(p,True);right=summarize(q,True)
    compact=bounds(summarize(p),summarize(q))
    expanded=bounds(left,right)
    assert all(compact[s]["two"]==expanded[s]["two"] for s in ("pooled","grouped"))
    moving,gains=paired(p,q)
    result={k:restricted(i,gains,moving,left,right) for i,k in enumerate(("all","two","three"),1)}
    assert math.isclose(result["all"]["moved"],100*standard["changed"],abs_tol=1.e-12,rel_tol=0)
    assert math.isclose(result["all"]["gain"],100*standard["gain"],abs_tol=1.e-12,rel_tol=0)
    return result


def analyze(root=ROOT):
    return {key:panel(*grids(root,key)) for key in LIBRARY}


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT)
    print(json.dumps(analyze(parser.parse_args().data),allow_nan=False,sort_keys=True))
