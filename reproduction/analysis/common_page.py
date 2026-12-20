"""One fixed page versus one decision per recipient on a complete answer matrix."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import argparse
import json
import numpy as np
from . import census
from .document_answers import joint

doc = census.doc
METRICS = census.METRICS
NAMES = ("C","U","V","Z","F","Share","C-U","V-U","V-C")
FAMILY = ("MP.U-C","External.C-U","MP.V-U","External.V-U")
EPS = 1e-10


def validate(x,h):
    assert x.ndim==2 and x.shape[0]>0 and x.shape[1]>0
    assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1
    assert h.shape==(len(x),) and h.dtype.kind in "iu" and h.min()>=0 and h.max()<x.shape[1]


def scores(x,h):
    """Rows are distinct recipients, columns are physical pages, h is the selector."""
    validate(x,h)
    selected = x[np.arange(len(x)),h]
    means = x.mean(axis=0)
    c,u,v = selected.mean(),means.max(),x.max(axis=1).mean()
    z,first,share = means.mean(),means[0],means[h].mean()
    assert 0<=c<=v+EPS and max(share,z,first)<=u+EPS and u<=v+EPS
    assert np.isclose((v-u)-(v-c),c-u,rtol=0,atol=1e-12)
    return np.asarray((c,u,v,z,first,share,c-u,v-u,v-c))


def bounds(x,h,mask):
    """Sharp endpoints for the mean score difference with a common column."""
    validate(x,h)
    assert mask.shape==x.shape and mask.dtype.kind=="b"
    chosen = h[:,None]==np.arange(x.shape[1])
    ends = []
    for up in (False,True):
        y = np.where(mask,chosen if up else ~chosen,x)
        ends.append(float(scores(y,h)[6]))
    assert ends[0]-EPS<=scores(x,h)[6]<=ends[1]+EPS
    return ends


def display(grades,picks,flags,keep,weight):
    """Use the original suppliers for Share even if only some recipients remain."""
    n,m,g = grades.shape
    assert n==len(picks) and g==len(METRICS)
    assert keep.shape==(n,) and keep.dtype.kind=="b"
    if not keep.any():
        return None
    x,h = grades[keep],picks[keep]
    assert flags.shape==(len(census.TAGS),n,m) and flags.dtype.kind=="b"
    assert not (flags[0]&~flags[1]).any()
    v = np.array([scores(x[:,:,a],h) for a in range(g)])
    v[:,5] = x.mean(axis=0)[picks].mean(axis=0)
    assert (v[:,5]<=v[:,1]+EPS).all()
    span = np.array([bounds(x[:,:,0],h,mask[keep]) for mask in flags])
    assert span[1,0]-EPS<=span[0,0] and span[1,1]+EPS>=span[0,1]
    used = len(set(h.tolist()))
    if used==1:
        assert (v[:,6]<=EPS).all() and span[:,1].max()<=EPS
    if len(h)==1:
        assert (abs(v[:,7])<=EPS).all()
    return dict(n=len(h),m=m,used=used,weight=weight*len(h),values=v,bounds=span)


def records(obj,table,k):
    names = ("main","drop_repeated") if k=="long" else ("main",)+census.EXTERNAL
    out = {name:[] for name in names}
    for e,q in zip(obj[k],table[k],strict=True):
        h = np.asarray(census.row_check(e,q),int)
        y = np.asarray([census.credits(r) for r in q["answers"]])
        flags = np.asarray([[[bool(z[0][3] or z[0][pos]) for z in r]
                              for r in q["answers"]] for pos in (4,5)],bool)
        allowed = [census.select(k,e,kind,i,obj) for i,kind in enumerate(q["formats"])]
        weight = doc.weight(obj,k,e,False)
        for name in names:
            keep = np.asarray([name in d for d in allowed],bool)
            row = display(y,h,flags,keep,weight)
            if row is not None:
                out[name].append(row)
    a = out["main"]
    assert (len(a),sum(r["n"] for r in a),sum(r["m"] for r in a),
            sum(r["m"]*r["n"] for r in a))==census.SIZES[k]
    return out


def overview(rows):
    if not rows:
        return dict(displays=0,requests=0)
    mass = sum(r["weight"] for r in rows)
    assert isinstance(mass,Fraction) and mass>0
    w = np.array([float(r["weight"]/mass) for r in rows])
    assert abs(w.sum()-1)<EPS
    values = np.stack([r["values"] for r in rows])
    average = np.einsum("i,ijk->jk",w,values)
    spans = np.einsum("i,ijk->jk",w,[r["bounds"] for r in rows])
    summary = {}
    for t,key in enumerate(METRICS):
        delta = values[:,t,6]
        positive = int((delta>EPS).sum())
        negative = int((delta< -EPS).sum())
        z = dict(zip(NAMES,map(float,average[t]),strict=True))
        z["displays"] = dict(positive=positive,negative=negative,
                             tied=len(rows)-positive-negative)
        assert abs(z["C-U"]-z["V-U"]+z["V-C"])<EPS
        summary[key] = z
    return dict(displays=len(rows),requests=sum(r["n"] for r in rows),mass=str(mass),
                multiple_picks=sum(r["used"]>1 for r in rows),
                picks=dict(sorted(Counter(str(r["used"]) for r in rows).items())),
                scores=summary,bounds=dict(zip(census.TAGS,spans.tolist(),strict=True)))


def calibrated(center,reps):
    """Calibrate over all four contrasts, but test only the first two for separation."""
    family = joint(FAMILY,center,reps)
    all_four = family.pop("supported")
    separated = family["valid"] and all(family["interval"][key]["low"]>0 for key in FAMILY[:2])
    assert not all_four or separated
    return dict(all_positive=all_four,separated=separated,**family)


def uncertainty(obj,banks,panels,wider=False):
    """The comparison family is distinct from the primary answer-census family."""
    rng = np.random.Generator(np.random.PCG64(261318))
    groups,active,center,reps = [],[],[],[]
    for k,sign in zip(doc.PANELS,(-1,1),strict=True):
        n,idx = doc.units(obj,k,wider)
        mat = np.zeros((n,3))
        for i,row in zip(idx,banks[k],strict=True):
            w = float(row["weight"])
            c,u,v = row["values"][0,:3]
            mat[i] += w*np.array([sign*(c-u),v-u,1.])
        groups.append(n)
        active.append(int((mat[:,2]>0).sum()))
        t = panels[k]["main"]["scores"]["ANLS"]
        mean = mat[:,:2].sum(axis=0)/mat[:,2].sum()
        assert np.allclose(mean,[sign*t["C-U"],t["V-U"]],rtol=0,atol=EPS)
        center.append(mean)
        reps.append(doc.sample(rng,mat,10000))
    assert groups==([315,114] if wider else [396,119])
    assert wider or active==[341,119]
    def pair(mp,ext):
        return np.stack((mp[...,0],ext[...,0],mp[...,1],ext[...,1]),axis=-1)
    out = calibrated(pair(*center),pair(*reps))
    return dict(groups=groups,active=active,seed=261318,replicates=10000,**out)


def examine(obj,table):
    doc.validate(obj)
    assert table["mode"]=="census" and table["physical"]==census.design.digest(obj)
    panels,banks = {},{}
    for k in doc.PANELS:
        variants = records(obj,table,k)
        bank = banks[k] = variants["main"]
        result = panels[k] = {p:overview(v) for p,v in variants.items()}
        sizes = {"two":[r for r in bank if r["n"]==2],
                 "three_four":[r for r in bank if r["n"] in (3,4)],
                 "five_plus":[r for r in bank if r["n"]>=5]}
        result["sizes"] = {name:overview(rows) for name,rows in sizes.items()}
        assert sum(r["requests"] for r in result["sizes"].values())==result["main"]["requests"]
    return dict(panels=panels,main=uncertainty(obj,banks,panels),
                wider=uncertainty(obj,banks,panels,True))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=doc.data.DATA)
    print(json.dumps(examine(*census.read(parser.parse_args().data)),allow_nan=False,sort_keys=True))
