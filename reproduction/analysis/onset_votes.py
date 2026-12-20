"""Regrade the same photo requests with ten answers. No resampling or generation."""
from pathlib import Path
from functools import lru_cache
from itertools import product
import argparse
import json
import numpy as np
from rerun import onset_history as h

FILE="onset_votes.json.gz"
NAMES=("gain","P","Q","change")
MASKS=("all","disjoint","overlap")
POINTS=("designated","fraction","consensus")


def paired(key,root,counts,extra):
    grid=h.read(root/"grids"/(key+".json.gz"))
    grades,cap,tie=h.joined(key,grid,extra)
    assert counts["grid_sha256"]==h.digest(grid)
    paired=[]
    split=[]
    for row,z in zip(grid["examples"],counts["examples"],strict=True):
        assert set(z)==set(h.KEY)|{"disjoint","P","Q"}
        assert all(type(z[k]) is int and z[k]==row[k] for k in h.KEY)
        assert type(z["disjoint"]) is int and z["disjoint"] in (0,1)
        assert all(len(z[f])==9 and all(type(n) is int and 0<=n<=10 for n in z[f]) for f in ("P","Q"))
        assert z["P"][::4]==z["Q"][::4]
        assert row["consensus"]==[min(10,3*n)/10 for n in z["Q"]]
        for f,field in (("P","whole_prefix"),("Q","score")):
            assert all(not a or n>=5 for a,n in zip(row[field],z[f],strict=True))
        cols=h.BMCO[row["slot"]]
        paired.append([[z[f][j] for j in cols] for f in ("P","Q")])
        split.append(z["disjoint"])
    disjoint=np.array(split,bool)
    flags=tie|cap
    assert disjoint.sum()==74*8 and np.array_equal(disjoint,np.repeat(disjoint[::8],8))
    return grades["default"],np.asarray(paired,dtype=np.int64),flags,disjoint


def terms(grades):
    """Rows are unnormalized amounts of credit in integer grade units."""
    b,m,c,o=np.moveaxis(grades,2,0)
    assert np.array_equal(b[:,0],b[:,1]) and np.array_equal(o[:,0],o[:,1])
    g=np.maximum(0,o-b)
    y=np.maximum(0,np.minimum(m,o)-b)-np.maximum(0,np.minimum(c,o)-b)
    assert (np.abs(y)<=g).all()
    return np.column_stack([g[:,0],y,y[:,1]-y[:,0]])


@lru_cache(None)
def row_range(a):
    # Only six independent grades, since B and O are duplicated.
    choices=[(0,1) if x==-1 else (x,) for x in a]
    values=[]
    for b,o,mp,cp,mq,cq in product(*choices):
        gain=(1-b)*o
        p=gain*(mp-cp)
        q=gain*(mq-cq)
        values.append((gain,p,q,q-p))
    return [(min(c),max(c)) for c in zip(*values,strict=True)]


def bounds(bits,flags):
    z=np.where(flags,-1,bits).reshape(-1,8)
    assert np.array_equal(z[:,[0,3]],z[:,[4,7]])
    limits=np.asarray([row_range(tuple(r)) for r in z[:,[0,3,1,2,5,6]].tolist()])
    t=terms(bits)
    assert (limits[:,:,0]<=t).all() and (t<=limits[:,:,1]).all()
    return limits.sum(axis=0)


def panel(default,votes,flags):
    assert default.shape==votes.shape==flags.shape and votes.shape[1:]==(2,4)
    def reduce(z):
        return terms(z).sum(axis=0)
    entries=[]
    limits=[]
    for k in range(1,11):
        v=(votes>=k).astype(np.int64)
        entries.append(reduce(v))
        limits.append(bounds(v,flags))
    levels=np.array(entries)
    interval=np.asarray(limits)
    original=reduce(default)
    fraction=reduce(votes)
    consensus=reduce(np.minimum(10,3*votes))
    assert np.array_equal(fraction,levels.sum(axis=0))
    assert np.array_equal(consensus,np.array([3,3,3,1]+[0]*6)@levels)
    def row(z):
        return dict(zip(NAMES,z.tolist(),strict=True))
    return dict(n=len(default),flagged=int(flags.any(axis=(1,2)).sum()),
        designated=row(original),fraction=row(fraction),consensus=row(consensus),
        threshold=[row(x) for x in levels],threshold_flags=[row(x) for x in interval],
        envelope=row(np.stack([levels.min(axis=0),levels.max(axis=0)],axis=1)),
        free=row(np.stack([interval[:,:,0].min(axis=0),interval[:,:,1].max(axis=0)],axis=1)))


def analyze(root=h.DATA):
    votes=h.read(root/FILE)
    extra=h.read(root/h.SUPPLEMENT)
    assert set(votes)==set(h.DATASETS[0])
    split=None
    output={}
    for key in h.DATASETS[0]:
        default,v,flags,m=paired(key,root,votes[key],extra[key])
        if split is not None:assert np.array_equal(split,m)
        split=m
        masks=(np.ones(len(m),bool),m,~m)
        panels={u:panel(default[t],v[t],flags[t]) for u,t in zip(MASKS,masks,strict=True)}
        a,b,c=panels.values()
        assert a["n"]==b["n"]+c["n"]==1088 and a["flagged"]==b["flagged"]+c["flagged"]
        for metric in NAMES:
            for field in POINTS:
                assert a[field][metric]==b[field][metric]+c[field][metric]
            for k in range(10):
                assert a["threshold"][k][metric]==b["threshold"][k][metric]+c["threshold"][k][metric]
                for j in (0,1):
                    assert a["threshold_flags"][k][metric][j]==(
                        b["threshold_flags"][k][metric][j]+c["threshold_flags"][k][metric][j])
        output[key]=panels
    return output


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=h.DATA)
    print(json.dumps(analyze(p.parse_args().data),sort_keys=True,allow_nan=False))
