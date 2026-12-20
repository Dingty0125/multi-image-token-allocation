"""Compare unit suffix multipliers with equal nominal image sums on the two-page panel."""
from collections import Counter
from itertools import product
from pathlib import Path
import argparse
import gzip
import json
import numpy as np

from . import preview
from .page_onset import (DATA, FIELDS, MARKS, GRADES, weighting, by_group, counts,
                         flag_counts)
from .neutral_precision import simultaneous, groups, exact_outer, rational_text

KEYS=("npeval7","npevals")
RATIOS=(7,3)
ARMS=("B","M","C","R","O")
CODES=("000","001","100","101","111")
ALL=("RO","MC","MR","RC")
KEPT=("KMC","KMR","KRC")
TERMS=ALL+KEPT
SEED,DRAWS,ORDER=261492,100000,95001


def orient(outcomes,slot,ratio):
    """The equal-count B row is shared by both directions at a given ratio."""
    z=np.asarray(outcomes)
    side=np.asarray(slot)
    assert ratio in RATIOS and z.shape==(len(side),18) and np.isin(side,[0,1]).all()
    assert np.array_equal(z[:,4],z[:,13])
    idx=np.array([[4,5,7,6,8],[4,3,1,2,0]])[side]+(9 if ratio==3 else 0)
    return np.take_along_axis(z,idx,axis=1)


def read(root,key,slots):
    data=json.loads(gzip.decompress((root/"neutral_page"/(key+".json.gz")).read_bytes()))
    assert data.keys()=={"name","groups","examples"} and data["name"]==key and data["groups"]==173
    rows=data["examples"]
    prior=preview.load(root/"grids"/("mpp"+key[2:]+".json.gz"))["examples"]
    assert len(rows)==len(prior)==len(slots)==834
    tags=[tuple(r[k] for k in FIELDS) for r in rows]
    assert tags==sorted(tags)==[tuple(r[k] for k in FIELDS) for r in prior]
    assert len({t[:3] for t in tags})==834 and all(type(i) is int for t in tags for i in t)
    group,display,_,identity,slot,annotated=np.asarray(tags).T
    assert np.array_equal(np.unique(group),np.arange(173))
    assert np.array_equal(np.unique(display),np.arange(184))
    assert slot.tolist()==slots and np.isin(annotated,[0,1]).all() and (slot!=annotated).sum()==126
    u,first,inv,n=np.unique(identity,return_index=True,return_inverse=True,return_counts=True)
    assert np.array_equal(u,np.arange(831)) and Counter(n)=={1:828,2:3}
    for x in (group,display,slot):assert np.array_equal(x,x[first][inv])
    for r in rows:
        assert set(r)==set(FIELDS+MARKS)
        for k in MARKS:
            assert len(r[k])==18
            for v in r[k]:
                if k=="score":assert type(v) in (int,float) and (v==0. or .5<=v<=1.)
                elif k=="length":assert type(v) is int and 1<=v<=32
                else:assert type(v) is int and v in (0,1)
    x={k:np.asarray([r[k] for r in rows]) for k in MARKS}
    for k,v in x.items():
        assert v.shape==(834,18) and np.array_equal(v[:,4],v[:,13])
        if k not in GRADES:assert np.array_equal(v,v[first][inv])
    assert np.array_equal(x["score"]==1,x["exact"])
    assert np.all(x["first"]<=x["tie"]) and np.all((x["cap"]==0)|(x["length"]==32))
    return tags,x,n[inv]==1


def credits(z):
    """Order B, M, C, R, O. Compute the threshold overlap before any averaging."""
    z=np.asarray(z,dtype=float)
    assert z.ndim==2 and z.shape[1]==5 and np.all((z>=0)&(z<=1))
    keep=np.maximum(0.,np.minimum(z,z[:,4:])-z[:,:1])
    assert (keep[:,0]==0).all() and np.array_equal(keep[:,4],np.maximum(0.,z[:,4]-z[:,0]))
    assert np.all(keep<=keep[:,4:])
    return keep


def contrasts(z,keep=None):
    z=np.asarray(z,dtype=float)
    if keep is None:keep=credits(z)
    def apply(x,s):
        return x[:,ARMS.index(s[-2])]-x[:,ARMS.index(s[-1])]
    out=np.column_stack([apply(z,s) for s in ALL]+[apply(keep,s) for s in KEPT])
    for j in (1,4):assert np.allclose(out[:,j]-out[:,j+1],out[:,j+2],rtol=0,atol=1.e-14)
    return out


def envelope(row,flag,literal):
    """Each free arm has a single value, including B and O, within a record."""
    z=np.asarray(row,dtype=float)
    marked=np.asarray(flag,dtype=bool)
    assert z.shape==marked.shape==(5,)
    if literal:assert np.isin(z,[0.,1.]).all()
    vertices=[0.,1.] if literal else np.unique(np.r_[0.,1.,z[~marked]])
    trials=list(product(*(vertices if f else (v,) for v,f in zip(z,marked,strict=True))))
    estimates=contrasts(trials)
    return np.column_stack((estimates.min(axis=0),estimates.max(axis=0)))


def levels(z,group):
    w=100*weighting(group)
    keep=credits(z)
    y=contrasts(z,keep)
    _,index=np.unique(group,return_inverse=True)
    means=np.asarray(groups(z,index).mean(axis=0),dtype=float)
    assert np.allclose(means,w@y,atol=1.e-10,rtol=0)
    return dict(records=len(group),components=len(np.unique(group)),
                positive=counts(group,z[:,4]>z[:,0]),
                all=dict(zip(ARMS,(w@z).tolist())),
                kept=dict(zip(ARMS,(w@keep).tolist())),
                effects=dict(zip(TERMS,means.tolist())))


def sensitivity(z,flags,group,literal):
    point=contrasts(z)
    outer=np.repeat(point[:,:,None],2,axis=2)
    for i in np.flatnonzero(flags.any(axis=1)):
        outer[i]=envelope(z[i],flags[i],literal)
    assert (outer[:,:,0]<=point+1.e-14).all() and (outer[:,:,1]>=point-1.e-14).all()
    raw=np.einsum("i,ijk->jk",100*weighting(group),outer)
    checked=exact_outer(z,flags,group,literal)
    assert np.allclose(np.asarray(checked,dtype=float),raw,atol=1.e-10,rtol=0)
    return dict(zip(TERMS,checked))


def sign(lo,hi):
    assert lo<=hi
    return int(lo>0)-int(hi<0)


def decide(record,est):
    assert len(est)==7
    signed={}
    for name,e in zip(TERMS,est,strict=True):
        assert abs(record["effects"][name]-e["value"])<1.e-10
        pair=record["outer"][name]
        f=sign(*pair)
        e["bounds_exact"]=[rational_text(x) for x in pair]
        e["bounds"]=record["outer"][name]=list(map(float,pair))
        e["flag_direction"]=f
        b=e["bootstrap_direction"]
        assert (b is None)==(e["low"] is None)
        if b is not None and "underflow" not in e:assert b==sign(e["low"],e["high"])
        e["direction"]=b if b==f or b is None else 0
        signed[name]=e["direction"]
    record["intervals"]=dict(zip(TERMS,est))
    record["reversal"]={label:{signed[k+"MC"],signed[k+"MR"]}=={-1,1}
                        for label,k in (("all",""),("kept","K"))}

def analyze(root=DATA):
    slots=preview.replay(root/"preview.json.gz")
    panels={}
    shared=None
    tables={g:[] for g in GRADES}
    for key in KEYS:
        tags,x,single=read(root,key,slots)
        if shared is None:shared=tags
        assert tags==shared and single.sum()==828
        group,_,_,identity,side,annotation=np.asarray(tags).T
        marks={k:x[k].astype(bool) for k in ("tie","cap","first")}
        marks["free"]=marks["tie"]|marks["cap"]
        current=dict(misses=counts(group,side!=annotation),all_flags={
            k:flag_counts(v,group,identity) for k,v in marks.items()})
        for r in RATIOS:
            flags={k:orient(v,side,r) for k,v in marks.items()}
            part=dict(flags={k:flag_counts(v,group,identity) for k,v in flags.items()})
            for g in GRADES:
                z=orient(x[g].astype(float),side,r)
                info=levels(z,group)
                info["without_repeats"]=levels(z[single],group[single])
                info["outer"]=sensitivity(z,flags["free"],group,g=="exact")
                part[g]=info
                cell=groups(z,group)
                assert np.allclose(np.asarray(cell,dtype=float),by_group(group,100*contrasts(z)),
                                   atol=1.e-10,rtol=0)
                tables[g].append(cell)
            current[str(r)]=part
        panels[key]=current
    boot={}
    for g in GRADES:
        table=np.column_stack(tables[g])
        assert table.shape==(173,28)
        estimates,boot[g]=simultaneous(table,draws=DRAWS,order=ORDER,seed=SEED)
        for j,(key,r) in enumerate(product(KEYS,RATIOS)):
            decide(panels[key][str(r)][g],estimates[j*7:j*7+7])
    return dict(codes=dict(zip(ARMS,CODES)),panels=panels,bootstrap=boot)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data",type=Path,default=DATA)
    print(json.dumps(analyze(a.parse_args().data),sort_keys=True,allow_nan=False))
