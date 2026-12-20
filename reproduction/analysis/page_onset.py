"""Integrate response transitions on the two-page panel. No model, answers or images required."""
import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np
from . import preview

DATA=preview.FILE.parent
KEYS=("poeval7","poevals")
GRADES=("score","exact")
LABELS=("neither","C","M","both")
TITLES=("P","Q","delta","movement","forward","reverse")
SEED,DRAWS,ORDER=261400,100000,95000
FIELDS=("group","display","iteration","input_group","slot","annotated")
MARKS=("first","tie","cap","length","score","exact")
CHANGES=("text","length","cap","margin","first","score","exact")
SIGN=np.array([0.,-1.,1.,0.])


def transitions(values):
    """One 4 x 4 table per row (b, o, mP, cP, mQ, cQ), in units of full credit."""
    z=np.asarray(values,dtype=float)
    assert z.ndim==2 and z.shape[1]==6 and ((z>=0)&(z<=1)).all()
    b,o,mp,cp,mq,cq=z.T
    bins=np.empty((len(z),4,4))
    for i,j in product(range(4),repeat=2):
        lo=b
        hi=o
        for t,u in ((i&1,cp),(i&2,mp),(j&1,cq),(j&2,mq)):
            if t:hi=np.minimum(hi,u)
            else:lo=np.maximum(lo,u)
        bins[:,i,j]=np.maximum(0.,hi-lo)
    assert np.allclose(bins.sum(axis=(1,2)),np.maximum(0.,o-b),rtol=0,atol=1.e-14)
    return bins


def stats(bins):
    """Levels, difference, movement and two switch masses with a common denominator."""
    p=np.einsum("ijk,j->i",bins,SIGN)
    q=np.einsum("ijk,k->i",bins,SIGN)
    moving=bins[:,~np.eye(4,dtype=bool)].sum(axis=1)
    out=np.column_stack((p,q,q-p,moving,bins[:,1,2],bins[:,2,1]))
    # Signed totals on a large panel can almost cancel. Bound rounding by the
    # total represented mass, and check a direct off-diagonal calculation too.
    tol=1.e-14*np.maximum(1.,bins.sum(axis=(1,2)))
    net=np.einsum("ijk,jk->i",bins,SIGN[None,:]-SIGN[:,None])
    assert (abs(net-(q-p))<=tol).all() and (abs(net)<=2*moving+tol).all()
    return out


def levels(values):
    b,o,mp,cp,mq,cq=values.T
    def matched(x):
        return np.maximum(0.,np.minimum(x,o)-b)
    p=matched(mp)-matched(cp)
    q=matched(mq)-matched(cq)
    return np.column_stack((p,q,q-p))


def contributions(values):
    mass=transitions(values)
    y=stats(mass)
    assert np.allclose(y[:,:3],levels(values),atol=1.e-14,rtol=0)
    return mass,y


def envelope(z,marked,literal):
    """The two anchors enter once. Ordering vertices suffice for piecewise linear credit."""
    z=np.asarray(z,dtype=float)
    marked=np.asarray(marked,dtype=bool)
    assert z.shape==marked.shape==(6,)
    if literal:assert np.isin(z,[0.,1.]).all()
    candidates=[0.,1.] if literal else np.unique(np.r_[0.,1.,z[~marked]])
    possible=list(product(*[candidates if f else (v,) for f,v in zip(marked,z)]))
    y=stats(transitions(possible))
    return np.stack((y.min(axis=0),y.max(axis=0)),axis=1)


def weighting(group):
    """One equal unit per nonempty component, then one equal share per record."""
    u,index,n=np.unique(group,return_inverse=True,return_counts=True)
    w=1./(len(u)*n[index])
    assert len(group) and np.isclose(w.sum(),1.)
    return w


def by_group(group,values):
    assert np.array_equal(np.unique(group),np.arange(173))
    return np.stack([values[group==g].mean(axis=0) for g in range(173)])


def counts(group,which):
    return dict(records=int(which.sum()),components=int(len(np.unique(group[which]))))


def details(mat):
    """Either raw integrated credit on the panel or equal-component contributions in points."""
    g=float(mat.sum())
    p,q,d,mv,f,r=stats(mat[None])[0].tolist()
    both_in=float(mat[:3,3].sum())
    both_out=float(mat[3,:3].sum())
    direct=2*(f-r)
    residual=d-direct
    split_both=float(mat[3,:]@SIGN-mat[:,3]@SIGN)
    split_neither=float(mat[0,:]@SIGN-mat[:,0]@SIGN)
    assert np.isclose(split_both+split_neither,residual,atol=1.e-10)
    assert abs(d)<=2*g+1.e-10 and mv<=g+1.e-10
    return dict(matrix=mat.tolist(),gain=g,P=p,Q=q,delta=d,movement=mv,
                forward=f,reverse=r,direct=direct,residual=residual,
                both_in=both_in,both_out=both_out,both_net=split_both,neither_net=split_neither)


def summary(z,group,total=173):
    if not len(group):return dict(records=0,components=0,empty=total)
    w=weighting(group)
    bins,y=contributions(z)
    hit=z[:,1]>z[:,0]
    weighted=details(np.einsum("i,ijk->jk",100*w,bins))
    raw=details(bins.sum(axis=0))
    assert np.allclose([weighted[k] for k in TITLES],100*(w@y),atol=1.e-10)
    g=weighted["gain"]
    ratios={k:(100*weighted[k]/g if g>0 else None) for k in ("P","Q","delta")}
    return dict(records=len(group),components=len(np.unique(group)),empty=total-len(np.unique(group)),
                positive=counts(group,hit),raw=raw,points=weighted,per_gain=ratios)


def outside(z,group):
    p=z[:,2]-z[:,3]
    q=z[:,4]-z[:,5]
    full=np.column_stack((p,q,q-p))
    rest=full-levels(z)
    f=100*weighting(group)
    return dict(full=dict(zip(TITLES[:3],(f@full).tolist())),other=dict(zip(TITLES[:3],(f@rest).tolist())))


def distinct(z,group,identity):
    """Average arm grades on repeated references before taking any min, max or difference."""
    u,first,which,num=np.unique(identity,return_index=True,return_inverse=True,return_counts=True)
    assert (group[first][which]==group).all()
    merged=np.zeros((len(u),6))
    np.add.at(merged,which,z)
    merged/=num[:,None]
    keep=num[which]==1
    return dict(merged=summary(merged,group[first]),unique=summary(z[keep],group[keep]))

def flag_counts(x,group,identity):
    """Count row instances and also distinct input-by-column generations."""
    _,first,rev=np.unique(identity,return_index=True,return_inverse=True)
    assert np.array_equal(x[first][rev],x)
    return dict(**counts(group,x.any(axis=1)),inputs=int(x[first].any(axis=1).sum()),
                marked=int(x.sum()),calls=int(x[first].sum()),denominator=int(x[first].size))


def freedom(values,flags,group,literal):
    affected=flags.any(axis=1)
    observed=stats(transitions(values))
    intervals=np.repeat(observed[:,:,None],2,axis=2)
    for i in np.nonzero(affected)[0]:
        intervals[i]=envelope(values[i],flags[i],literal)
    assert (intervals[:,:,0]<=observed+1.e-14).all() and (intervals[:,:,1]>=observed-1.e-14).all()
    bounds=np.einsum("i,ijk->jk",100*weighting(group),intervals)
    return dict(bounds=dict(zip(TITLES,bounds.tolist())),
                clear=summary(values[~affected],group[~affected]))


def orient(x,slot):
    """B and O are shared. M varies weight at fixed counts. C varies counts at fixed weight."""
    x=np.asarray(x)
    slot=np.asarray(slot)
    assert x.shape==(len(slot),18) and np.isin(slot,[0,1]).all()
    assert np.array_equal(x[:,[0,4,8]],x[:,[9,13,17]])
    ix=np.array([[4,8,5,7,14,16,0],[4,0,3,1,12,10,8]])[slot]
    u=np.take_along_axis(x,ix,axis=1)
    return u[:,:6],u[:,6]


def read(root,key,slots):
    path=root/"page_onset"/(key+".json.gz")
    obj=json.loads(gzip.decompress(path.read_bytes()))
    assert set(obj)=={"name","examples","groups"} and obj["name"]==key and obj["groups"]==173
    rows=obj["examples"]
    old=preview.load(root/"grids"/("mpp"+key[2:]+".json.gz"))["examples"]
    assert len(rows)==len(old)==len(slots)==834
    tags=[tuple(r[k] for k in FIELDS) for r in rows]
    assert tags==[tuple(r[k] for k in FIELDS) for r in old]==sorted(tags)
    assert all(set(r)==set(FIELDS+MARKS+("changed",)) and set(r["changed"])==set(CHANGES) for r in rows)
    assert all(type(x) is int for t in tags for x in t)
    assert all(type(y) is int and y in (0,1) for r in rows for k in CHANGES for y in r["changed"][k])
    for r in rows:
        for k in MARKS:
            assert len(r[k])==18
            for x in r[k]:
                if k=="score":assert type(x) in (float,int) and (x==0 or .5<=x<=1)
                elif k=="length":assert type(x) is int and 1<=x<=32
                else:assert type(x) is int and x in (0,1)
    group,display,_,identity,slot,annotated=np.asarray(tags).T
    assert np.array_equal(group,np.sort(group)) and np.array_equal(np.unique(group),np.arange(173))
    assert np.array_equal(np.unique(display),np.arange(184))
    assert Counter(Counter(identity).values())=={1:828,2:3}
    assert np.array_equal(np.unique(identity),np.arange(831))
    assert slot.tolist()==slots and np.isin(annotated,[0,1]).all() and (slot!=annotated).sum()==126
    _,first,ids=np.unique(identity,return_index=True,return_inverse=True)
    for col in (group,display,slot):assert np.array_equal(col,col[first][ids])
    cur={k:np.asarray([r[k] for r in rows]) for k in MARKS}
    for k,x in cur.items():
        assert x.shape==(834,18)
        if k not in GRADES:assert np.array_equal(x[first][ids],x)
        orient(x,slot)
    assert np.array_equal(cur["score"]==1,cur["exact"])
    assert (cur["first"]<=cur["tie"]).all() and ((cur["cap"]==0)|(cur["length"]==32)).all()
    prev={k:np.asarray([r[k][:9] for r in old]) for k in GRADES+("cap",)}
    diff={k:np.asarray([r["changed"][k] for r in rows]) for k in CHANGES}
    assert all(x.shape==(834,9) for x in diff.values())
    for k,x in prev.items():assert np.array_equal(x!=cur[k][:,9:],diff[k])
    for k in GRADES:assert (diff[k]<=diff["text"]).all()
    assert (diff["first"]<=diff["margin"]).all()
    return tags,cur,prev,diff


def panel(root,key,slots):
    tags,cur,prev,diff=read(root,key,slots)
    group,_,_,identity,slot,annotated=np.asarray(tags).T
    markers={k:v.astype(bool) for k,v in cur.items() if k in ("tie","cap","first")}
    for k in ("first","tie"):markers[k+"_or_cap"]=markers[k]|markers["cap"]
    flags={k:orient(v,slot)[0] for k,v in markers.items()}
    report=dict(misses=counts(group,slot!=annotated),first_slot=counts(group,slot==0),
                flags={k:dict(all=flag_counts(markers[k],group,identity),
                              core=flag_counts(v,group,identity)) for k,v in flags.items()})
    report["drift"]={k:dict(**counts(group,x.any(axis=1)),entries=int(x.sum()),columns=x.sum(axis=0).tolist())
                         for k,x in diff.items()}
    table=[]
    for grade in GRADES:
        z,opp=orient(cur[grade].astype(float),slot)
        hist=prev[grade].astype(float)
        old,_=orient(np.column_stack((hist,hist)),slot)
        before=summary(old,group)
        result=summary(z,group)
        result["historical"]=dict(gain=before["points"]["gain"],Q=before["points"]["Q"],
                                  signed_drift=result["points"]["Q"]-before["points"]["Q"])
        # All arms in an estimate are from the same execution.
        modified=z.copy()
        modified[:,0]=np.maximum(z[:,0],opp)
        result["stricter"]=summary(modified,group)
        assert result["stricter"]["points"]["gain"]<=result["points"]["gain"]+1.e-11
        result.update(outside=outside(z,group),repeated=distinct(z,group,identity))
        result["flags"]={k:freedom(z,flags[k],group,grade=="exact") for k in ("first_or_cap","tie_or_cap")}
        report[grade]=result
        table.append(by_group(group,100*levels(z)))
    return tags,report,np.column_stack(table)

def simultaneous(table,draws=DRAWS,order=ORDER,seed=SEED):
    """Rows index components. Every column sees the same 173 whole-component draws."""
    table=np.asarray(table,dtype=float)
    n,d=table.shape
    assert 1<n and d>0 and np.isfinite(table).all() and 1<order<=draws
    center=table.mean(axis=0)
    live=np.ptp(table,axis=0)>0
    rng=np.random.Generator(np.random.PCG64(seed))
    dev=np.zeros((draws,d))
    for a in range(0,draws,1000):
        size=min(1000,draws-a)
        indices=rng.integers(n,size=(size,n))
        hist=np.bincount((indices+n*np.arange(size)[:,None]).ravel(),minlength=size*n).reshape(size,n)
        dev[a:a+size]=np.einsum("ij,jk->ik",hist,table)/n-center
    scale=dev.std(axis=0,ddof=1)
    assert (scale[live]>0).all()
    c=None
    if live.any():
        m=np.max(np.abs(dev[:,live])/scale[live],axis=1)
        c=float(np.partition(m,order-1)[order-1])
    estimates=[]
    for j,v in enumerate(center):
        t=dict(value=float(v),se=None,low=None,high=None)
        if live[j]:
            s=float(scale[j])
            t.update(se=s,low=float(v-c*s),high=float(v+c*s))
        estimates.append(t)
    metadata=dict(seed=seed,draws=draws,order=order,components=n,contrasts=d,calibrated=int(live.sum()),critical=c)
    return estimates,metadata


def decision(est):
    def sign(x):
        if x["low"] is None:return None
        return 1 if x["low"]>0 else -1 if x["high"]<0 else 0
    a,b,d=[sign(est[k]) for k in TITLES[:3]]
    return dict(P=a,Q=b,delta=d,reversal=bool(a and b and a*b<0))


def analyze(root=DATA):
    slots=preview.replay(root/"preview.json.gz")
    parts=[]
    panels={}
    common=None
    for key in KEYS:
        tags,panels[key],x=panel(root,key,slots)
        if common is None:common=tags
        assert tags==common
        parts.append(x)
    table=np.column_stack(parts)
    assert table.shape==(173,12)
    values,metadata=simultaneous(table)
    stream=iter(values)
    for key in KEYS:
        for grade in GRADES:
            r=panels[key][grade]
            items={k:next(stream) for k in TITLES[:3]}
            assert all(abs(t["value"]-r["points"][k])<1.e-10 for k,t in items.items())
            r.update(interval=items,decision=decision(items))
    assert next(stream,None) is None
    return dict(labels=list(LABELS),bootstrap=metadata,panels=panels)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    print(json.dumps(analyze(p.parse_args().data),allow_nan=False,sort_keys=True))
