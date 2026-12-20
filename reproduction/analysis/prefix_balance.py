"""Re-pair the same readings by nominal totals. Retrospective, with no new calls."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import argparse
import json
import math
from pathlib import Path

import numpy as np

from analysis import movement,photo_match
from onset_example import photos
from prefix_pairing import compare
from role_example import export

SEED,DRAWS,RANK=261435,100000,95000
TERMS=("a","b","skewed","balanced","change","overall_skewed","overall_balanced")
PHOTOS={"fmseen7":"familiar","fmnew7":"single"}


def terms(row):
    base,o,mp,cp,mq,cq=map(int,row)
    gain=int(o>base)
    a,b=mq-mp,cp-cq
    s,t=mp-cq,mq-cp
    assert a+b==(mq-cq)-(mp-cp) and a-b==t-s
    return a*gain,b*gain,s*gain,t*gain,(t-s)*gain,s,t


@lru_cache(maxsize=729)
def limits(pattern):
    """-1 frees an entire grade. Both appearances of each anchor stay linked."""
    answers=[terms(row) for row in product(*[(0,1) if t==-1 else (t,) for t in pattern])]
    return [(min(col),max(col)) for col in zip(*answers,strict=True)]


def panel(root,key):
    label,n,m=photo_match.PANEL[key]
    rows,groups,_,_,_,_,slots,*rest=photo_match.read(root,key)
    assert rest[-1]=="all"
    earlier=None
    for run in ("primary","exchange"):
        _,chosen=photo_match.grades(rows,run,slots)
        score=np.asarray(chosen["score"],dtype=np.int64)
        marks=(chosen["cap"]!=0)|(chosen["tie"]!=0)
        assert score.shape==marks.shape==(n*m,6)
        if earlier is None:
            earlier=score,marks
        else:
            assert np.array_equal(earlier[0],score) and np.array_equal(earlier[1],marks)
    score,marks=earlier
    full=np.array([terms(row) for row in score],dtype=np.int64)
    free=np.array([limits(tuple(p)) for p in np.where(marks,-1,score)],dtype=np.int64)
    totals=full.sum(axis=0)
    ranges=free.sum(axis=0)
    assert (ranges[:,0]<=totals).all() and (ranges[:,1]>=totals).all()
    # One observation per independent resampling unit, in the stored order.
    assert np.array_equal(groups,np.repeat(np.arange(n),m))
    return label,full.reshape(n,m,len(TERMS)).sum(axis=1),n*m,ranges.tolist()


def precision(panels,draws=DRAWS,order=RANK,seed=SEED):
    """Rank absolute standardized deviations by their exact squared ratios."""
    if not 1<order<=draws:raise ValueError("invalid order statistic")
    rng=np.random.Generator(np.random.PCG64(seed))
    cols=[]
    catalog=set()
    factor=draws*(draws-1)
    for name,groups,total,ranges in panels:
        n,t=groups.shape
        assert n>1 and t==len(TERMS) and total%n==0
        est=groups.sum(axis=0)
        # Raw count deviations are sufficient. Scale to points after calibration.
        dev=np.empty((draws,t),dtype=np.int64)
        for lo in range(0,draws,500):
            take=min(draws-lo,500)
            idx=rng.integers(0,n,(take,n),dtype=np.int64)
            dev[lo:lo+take]=groups[idx].sum(axis=1)-est
        for j,tag in enumerate(TERMS):
            values,hits=np.unique(np.abs(dev[:,j]),return_inverse=True)
            raw=dev[:,j].tolist()
            var=draws*sum(t*t for t in raw)-sum(raw)**2
            # A finite set of draws may have no spread even if input rows differ.
            assert var>=0 and (not var or np.ptp(groups[:,j])!=0)
            ratios=[F(k*k*factor,var) for k in values.tolist()] if var else []
            catalog.update(ratios)
            cols.append((name,tag,int(est[j]),ranges[j],total,var,ratios,hits))
    critical=None
    if catalog:
        sorted_ratios=sorted(catalog)
        rank={v:i for i,v in enumerate(sorted_ratios)}
        biggest=np.zeros(draws,dtype=np.int64)
        for *_,ratios,hits in cols:
            if ratios:
                np.maximum(biggest,np.asarray([rank[v] for v in ratios])[hits],out=biggest)
        threshold=sorted_ratios[int(np.partition(biggest,order-1)[order-1])]
        critical=math.sqrt(threshold)
    rows=[]
    for name,tag,v,bounds,total,var,ratios,hits in cols:
        result=dict(panel=name,name=tag,count=v,range=bounds,
                    point=100*v/total,se=None,low=None,high=None)
        if var:
            rad2=threshold*F(var,factor)
            radius=math.sqrt(rad2)
            far=abs(v)+radius
            near=float(v*v-rad2)/far if far else 0.
            lo,hi=(near,far) if v>=0 else (-far,-near)
            result.update(se=100*math.sqrt(F(var,factor))/total,
                          low=100*lo/total,high=100*hi/total)
        rows.append(result)
    return dict(draws=draws,order=order,seed=seed,critical=critical,rows=rows)


def paired_masks(root,name,modes):
    """Check each grade before aggregating. Drift can cancel within a pair."""
    def rows(swapped):
        return tuple(list(export(root,name,t,swapped)) for t in modes)
    primary,repeat=rows(False),rows(True)
    if primary!=repeat:
        raise ValueError("selected reading changed after exchange")
    result=compare(*primary)
    assert result==compare(*repeat)
    return result


def analyze(root=movement.ROOT):
    reports={}
    for key in movement.LIBRARY:
        report=compare(*movement.grids(root,key))
        if key in PHOTOS:
            assert report==compare(*photos(PHOTOS[key],exchange=True,root=root))
        reports[key]=report
    for name in PHOTOS.values():
        for modes in ("PQ","VD"):
            reports[name+"-"+modes]=paired_masks(root,name,modes)
    interval=precision([panel(root,key) for key in PHOTOS])
    assert len(reports)==14 and len(interval["rows"])==14
    for key,name in PHOTOS.items():
        data=reports[key]
        cross=data["crossed"]
        ref=[data["a"],data["b"],cross["first"],cross["second"],cross["shift"],
             data["overall"]["crossed_first"],data["overall"]["crossed_second"]]
        rows=[r for r in interval["rows"] if r["panel"]==name]
        assert (data["binary"] and data["equal_size"] and
                [v*data["requests"]/100 for v in ref]==[r["count"] for r in rows])
    return dict(panels=reports,precision=interval)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=movement.ROOT)
    print(json.dumps(analyze(parser.parse_args().data),default=float,sort_keys=True,allow_nan=False))
