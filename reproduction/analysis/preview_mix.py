"""How sensitive is shared improvement to the frequency of preview mistakes?

The assigned reading is frozen. Use the annotation only to label its stratum.
All reported means retain relative weights within the two original strata.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import lcm
from pathlib import Path
import json

from . import credit_scale as scales

sc=scales.sc
FIELDS=scales.FIELDS
RANGES={"recorded":(2,2),"flags":(5,8),"scale":(2,2),"joint":(5,8)}


def gains(x):
    o,z,h=x
    g=max(h-o,0)
    r=max(min(z,h)-o,0)
    return g,r,2*r-g


def flagged(y,free):
    """Use one new value for each free grade in the entire expression."""
    fixed=sorted({v for v,f in zip(y,free,strict=True) if not f}|{0,1})
    states=list(product(*(fixed if f else [v] for v,f in zip(y,free,strict=True))))
    def key(a,d):
        g,r,c=gains(a)
        return d*c,-g,a
    lo,hi=(min(states,key=lambda t:key(t,d)) for d in (1,-1))
    packet=gains(y)+gains(lo)+gains(hi)
    ref=sc.record(y,free)
    assert (packet[2],packet[5],packet[8])==(ref[11],ref[14],ref[17])
    return packet


def weight(rows,unit):
    if unit not in ("records","components") or not rows:
        raise ValueError("expected weighted records")
    groups=Counter(r[0] for r in rows)
    scale=lcm(*groups.values()) if unit=="components" else 1
    counts=[scale//groups[r[0]] if unit=="components" else 1 for r in rows]
    assert sum(counts)==scale*(len(groups) if unit=="components" else len(rows))
    return counts


def summarize(rows,unit):
    """Both stratum averages use a single set of thresholds, including one."""
    weights=weight(rows,unit)
    cuts=sorted({F(v) for _,y,_,_ in rows for v in y if v>0}|{F(1)})
    parts=[]
    for miss in (0,1):
        group=[(w,y,f) for w,(_,y,f,e) in zip(weights,rows,strict=True) if e==miss]
        if not group:
            raise ValueError("the two conditional distributions must exist")
        size=sum(w for w,_,_ in group)
        points=F(100,size)
        values=[F()]*9
        for w,y,f in group:
            for j,v in enumerate(flagged(y,f)):
                values[j]+=w*v
        observed=tuple(v*points for v in values)
        table={}
        previous=F()
        baseline=[F(),F(),F()]
        for t in cuts:
            line=[0]*9
            for w,y,f in group:
                bits=tuple(int(b>=t) for b in y)
                for j,v in enumerate(scales.CUT[bits,f]):line[j]+=v*w
            table[t]=tuple(v*points for v in line)
            for j,v in enumerate(table[t][:3]):baseline[j]+=v*(t-previous)
            previous=t
        assert tuple(baseline)==observed[:3]
        parts.append(dict(n=len(group),marks=sum(any(f) for _,_,f in group),
                          mass=F(size,sum(weights)),observed=observed,cuts=table))
    assert sum(a["mass"] for a in parts)==1 and sum(a["n"] for a in parts)==len(rows)
    return parts


def blend(x,y,q):
    if not 0<=q<=1:raise ValueError("invalid mixture mass")
    return tuple((1-q)*a+q*b for a,b in zip(x,y,strict=True))


def crossing(a,b):
    """All zeros of a straight line on [0,1]."""
    if a==b:return "all" if not a else "none"
    t=F(a,a-b)
    return str(t) if 0<=t<=1 else "none"


def ranges(parts,rates):
    """Use the same rate, cut and reporting rule for both strata."""
    a,b=parts
    assert a["cuts"].keys()==b["cuts"].keys()
    assert rates
    def extreme(family,col,d):
        candidates=[]
        for q in rates:
            def capture(cut,x,y):
                v=blend(x,y,q)
                g,r,c=v[col-2:col+1]
                assert 0<=r<=g and c==2*r-g
                candidates.append((d*c,-g,q,cut,r))
            if family in ("recorded","flags"):
                capture(F(),a["observed"],b["observed"])
            else:
                for cut,u in a["cuts"].items():
                    capture(cut,u,b["cuts"][cut])
        score,neg_g,q,cut,r=min(candidates)
        return dict(q=str(q),cut=str(cut) if cut else "original",G=str(-neg_g),R=str(r),C=str(d*score))
    out={}
    for family,(low,high) in RANGES.items():
        out[family]={"lower":extreme(family,low,1),"upper":extreme(family,high,-1)}
    for k in ("recorded","flags","scale","joint"):
        assert F(out[k]["lower"]["C"])<=F(out[k]["upper"]["C"])
    for k1,k2 in (("recorded","flags"),("recorded","scale"),("flags","joint"),("scale","joint")):
        assert F(out[k2]["lower"]["C"])<=F(out[k1]["lower"]["C"])
        assert F(out[k1]["upper"]["C"])<=F(out[k2]["upper"]["C"])
    return out


def report(parts,rates):
    a,b=parts
    def as_part(p):
        return dict(n=p["n"],marked=p["marks"],mass=str(p["mass"]),
                    observed=scales.pack(p["observed"]))
    points={name:scales.pack(blend(a["observed"],b["observed"],q)) for name,q in rates.items()}
    limits=ranges(parts,(F(0),max(rates.values())))
    return dict(match=as_part(a),miss=as_part(b),by_rate=points,cuts=len(a["cuts"]),
                zero=crossing(a["observed"][2],b["observed"][2]),interval=limits)


def analyze(root=sc.pages.DATA):
    if not __debug__:raise ValueError("enable assertions")
    root=Path(root)
    rows=list(scales.photo_rows(root))
    assert len(rows)==3132 and sum(x[3] for x in rows)==108
    blocks={"photos":summarize(rows,"records")}
    slots=sc.pages.preview.replay(root/"preview.json.gz")
    previous=None
    for key in sc.pages.KEYS:
        docs=[row for row,_ in scales.document_rows(root,key,slots)]
        assert len(docs)==834 and sum(x[3] for x in docs)==126
        tags=sc.pages.read(root,key,slots)[0]
        assert [(x[0],int(x[4]!=x[5])) for x in tags]==[(g,e) for g,_,_,e in docs]
        assert previous is None or previous==tags
        previous=tags
        blocks[key]=summarize(docs,"components")
    rates={"match":F(0),"photo":blocks["photos"][1]["mass"],"page":blocks["hpeval7"][1]["mass"]}
    assert rates["page"]==blocks["hpevals"][1]["mass"] and rates["photo"]==F(108,3132)
    return dict(rates={k:str(q) for k,q in rates.items()},
                panels={k:report(v,rates) for k,v in blocks.items()})


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=sc.pages.DATA)
    print(json.dumps(analyze(parser.parse_args().data),indent=2,sort_keys=True))
