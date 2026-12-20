"""Retrospective split of the linked recovery gaps. No resampling or model calls."""
import argparse
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from analysis import factor, hint, photo_match
import control_agreement as agreement
import onset_example as examples

ROOT=Path(__file__).resolve().parents[1]/"data"
LAYOUTS=("primary","exchange")
INDEX=[0,7,3,4,1,6]  # B O M_P C_P M_Q C_Q
TARGETS=("agree","differ","total","excess","P_differ","Q_differ")


def contribution(row):
    b,o,v,k,s,w=row
    g=(1-b)*o
    p=g*(v-k)
    q=g*(s-w)
    de=(q-p)*(s==k)
    dl=(q-p)*(s!=k)
    return de,dl,q-p,de-dl,p*(s!=k),q*(s!=k)


@lru_cache(maxsize=729)
def envelope(states):
    """Each free state 2 stands for one distinct grade, including a shared anchor."""
    if len(states)!=6 or any(x not in (0,1,2) for x in states):
        raise ValueError("expected six ternary states")
    rows=product(*[(0,1) if x==2 else (x,) for x in states])
    values=[contribution(row) for row in rows]
    assert len(values)==2**states.count(2)
    return tuple((min(v),max(v)) for v in zip(*values,strict=True))


def flags(y,free):
    assert y.shape==free.shape and y.shape[1]==6
    assert photo_match.binary(y) and photo_match.binary(free)
    events=Counter(tuple(row) for row in np.where(free,2,y).tolist())
    b,o=y.T[:2]
    marked=free.any(axis=1)
    initially=(b==0)&(o==1)
    may_qualify=((b==0)|(free[:,0]==1))&((o==1)|(free[:,1]==1))
    endpoints=[[sum(n*envelope(r)[i][j] for r,n in events.items()) for j in (0,1)]
               for i in range(len(TARGETS))]
    intervals=dict(zip(TARGETS,endpoints,strict=True))
    passes=intervals["total"][0]>0 and intervals["excess"][0]>0
    return dict(free=int(free.sum()),affected=int(marked.sum()),
                eligible=int((marked&initially).sum()),enter=int((~initially&may_qualify).sum()),
                bounds=intervals,positive_majority=passes)


def check_clip(first,second,output):
    """Use clipped widths, never endpoints of threshold bins."""
    sizes=Counter(r[0] for r in first)
    sums={k:[F(0)]*6 for k in ("agree","differ")}
    for (g,i,n,b,v,k,o),(h,j,m,a,s,w,t) in zip(first,second,strict=True):
        assert (g,i,n,b,o)==(h,j,m,a,t)
        weight=F(100,len(sizes)*sizes[g])
        split=agreement.clipped(b,o,v,k,s,w)
        for label in sums:
            for c,val in enumerate(split[label]):
                sums[label][c]+=weight*val
    for label,values in sums.items():
        assert dict(zip(agreement.FIELDS,values,strict=True))==output["points"][label]


def numeric(value):
    if isinstance(value,F):
        return int(value) if value.denominator==1 else float(value)
    raise TypeError(type(value))


def panel(values,groups):
    pair_sizes=Counter(groups.tolist())
    assert len(set(pair_sizes.values()))==1
    y,z=values[LAYOUTS[0]]
    assert all(np.array_equal(y,a) for a,_ in values.values())
    first,second=[],[]
    for i,(g,(b,o,v,k,s,w)) in enumerate(zip(groups.tolist(),y.tolist(),strict=True)):
        first.append((str(g),str(i),288,b,v,k,o))
        second.append((str(g),str(i),288,b,s,w,o))
    result=agreement.compare(first,second)
    check_clip(first,second,result)
    counts=result["counts"]
    observed=[counts["agree"]["shift"],counts["differ"]["shift"],counts["all"]["shift"],
              counts["excess"],counts["differ"]["P"],counts["differ"]["Q"]]
    assert list(map(sum,zip(*(contribution(r) for r in y.tolist()),strict=True)))==observed
    layouts={l:flags(*values[l]) for l in LAYOUTS}
    for details in layouts.values():
        for k,value in zip(TARGETS,observed,strict=True):
            a,b=details["bounds"][k]
            assert a<=value<=b
    return dict(groups=len(pair_sizes),requests=len(groups),counts=counts,flags=layouts,
                same_marks=all(np.array_equal(z,f) for _,f in values.values()),
                same_endpoints=layouts["primary"]["bounds"]==layouts["exchange"]["bounds"],
                robust=all(d["positive_majority"] for d in layouts.values()))


def load(root,sub,name,kind,n,per_group):
    src=json.loads(gzip.decompress((root/sub/(name+".json.gz")).read_bytes()))
    assert set(src)=={"name","panel","blocks","exchange","examples"}
    assert (src["name"],src["panel"],src["blocks"],src["exchange"])==(name,kind,n,"all")
    assert len(src["examples"])==n*per_group
    return src["examples"]


def analyze(root=ROOT):
    if not __debug__:raise RuntimeError("keep assertions enabled")
    photos={}
    for key,(tag,_,_) in photo_match.PANEL.items():
        rows,groups,_,_,_,_,slots,*_,tier=photo_match.read(root,key)
        assert tier=="all"
        values={}
        for run in LAYOUTS:
            _,z=photo_match.grades(rows,run,slots)
            values[run]=z["score"],z["tie"]|z["cap"]
        photos[tag]=panel(values,groups)
    cov,runs,_=factor.build(load(root,"factor","fxtext7","text",226,8))
    values={}
    for run in LAYOUTS:
        y,t,c=(factor.orient(runs[run][f],cov["slot"])[0][:,INDEX] for f in ("score","tie","cap"))
        values[run]=y,t|c
    photos["two"]=panel(values,cov["group"])
    cov,runs,_=hint.build(load(root,"hint","hteval7","hint",174,16))
    selected={run:hint.selected(runs[run],cov) for run in LAYOUTS}
    for text in hint.TEXTS:
        values={run:(y[text][:,INDEX],m[text][:,INDEX]) for run,(y,m,_) in selected.items()}
        photos[text]=panel(values,cov["group"])
    pages={}
    for reader,exact in product(("7B","Smol"),(False,True)):
        first,second=examples.pages(reader,exact,root)
        data=agreement.compare(first,second)
        assert data["requests"]==834 and data["groups"]==173
        check_clip(first,second,data)
        tag=reader+("_exact" if exact else "_anls")
        pages[tag]=dict(groups=data["groups"],requests=data["requests"],points=data["points"])
    return json.loads(json.dumps(dict(photos=photos,pages=pages),default=numeric,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",default=ROOT,type=Path)
    print(json.dumps(analyze(parser.parse_args().root),sort_keys=True,allow_nan=False))
