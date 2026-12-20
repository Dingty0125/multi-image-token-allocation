"""Do the same gains persist when the other image receives the larger allocation?"""
import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import numpy as np

from rerun import onset_history as h
from analysis import onset_votes as v

SEED=261399
# Grid order is first the site share of the chosen image, then its assigned weight share.
# Reflect both axes if the preview chose the other slot.
CELLS={"any":(), "also":(0,), "other":(0,), "single":(0,1,3), "cross":(0,1,3,2,6)}
RECORD=("gain","P","Q","change","C_to_M","M_to_C")
TERMS=RECORD[:4]


def oriented(key,root,extra,count=None):
    grid=h.read(root/"grids"/(key+".json.gz"))
    first,caps,ties=h.joined(key,grid,extra)
    rows=[r|s for r,s in zip(grid["examples"],extra["examples"],strict=True)]
    chosen=np.asarray([r["slot"] for r in rows])
    miss=chosen!=[r["annotated"] for r in rows]
    assert miss.sum()==h.REFERENCE[key][1]
    def direct(z):
        a=np.asarray(z,dtype=np.int64)
        assert a.shape==(len(rows),2,9)
        assert np.array_equal(a[:,0,::4],a[:,1,::4])
        b=np.where(chosen[:,None,None]==0,a,a[:,:,::-1])
        assert np.array_equal(b[:,0,::4],b[:,1,::4])
        return b
    def combine(u,t):
        return direct([[r[u],r[t]] for r in rows])
    grades={"default":combine("whole_prefix","score"),"literal":combine("whole_exact","exact")}
    flags=combine("whole_tie","tie")|combine("whole_cap","cap")
    for f,y in grades.items():
        assert np.array_equal(y[:,:,[4,5,7,8]],first[f])
    assert np.array_equal(flags[:,:,[4,5,7,8]],caps|ties)
    votes=None
    if count is not None:
        _,four,_,_=v.paired(key,root,count,extra)
        votes=direct([[r["P"],r["Q"]] for r in count["examples"]])
        assert np.array_equal(votes[:,:,[4,5,7,8]],four)
    return grades,flags.astype(bool),miss,votes


def selected(y,kind):
    """Encode each gate as a single shared lower and upper requirement.
    'also' requires success on the reverse O. Other restrictions require every
    selected rival to fail. Taking max of their credits implements this at every threshold.
    """
    b=y[:,0,4]
    o=y[:,0,8]
    if kind=="also":
        o=np.minimum(o,y[:,0,0])
    elif CELLS[kind]:
        b=np.maximum(b,np.max(y[:,:,list(CELLS[kind])],axis=(1,2)))
    return np.column_stack((b,o,y[:,:,5],y[:,:,7]))


def band(y,kind):
    """Use a shared gate on all logical calls. A -1 stands for a free grade."""
    inputs=[4]+([] if kind=="also" else list(CELLS[kind]))
    lo=y[:,:,inputs]
    hi=y[:,:,[8,0] if kind=="also" else [8]]
    lower=np.where((lo==1).any((1,2)),1,np.where((lo<0).any((1,2)),-1,0))
    upper=np.where((hi==0).any((1,2)),0,np.where((hi<0).any((1,2)),-1,1))
    bits=np.column_stack((lower,upper,y[:,:,5],y[:,:,7]))
    return np.array([span(tuple(row)) for row in bits.tolist()],dtype=np.int64)


@lru_cache(None)
def span(code):
    values=[]
    for b,o,mp,mq,cp,cq in product(*[(0,1) if x<0 else (x,) for x in code]):
        gain=o*(1-b)
        p=(mp-cp)*gain
        q=(mq-cq)*gain
        values.append((gain,p,q,q-p,int(q-p==2),int(q-p==-2)))
    return [(min(w),max(w)) for w in zip(*values,strict=True)]


def points(y,kind):
    b,o,mp,mq,cp,cq=selected(y,kind).T
    g=np.maximum(0,o-b)
    partial=lambda x:np.maximum(0,np.minimum(o,x)-b)
    p,q=partial(mp)-partial(cp),partial(mq)-partial(cq)
    return np.column_stack((g,p,q,q-p))


def labels(keys,x):
    return dict(zip(keys,x.tolist(),strict=True))


def summarize(y,kind,flags,miss):
    z=points(y,kind)
    raw=np.column_stack((z,z[:,3]==2,z[:,3]==-2))
    lim=band(np.where(flags,-1,y),kind)
    assert (lim[:,:,0]<=raw).all() and (lim[:,:,1]>=raw).all()
    use=flags[:,:,[4,5,7,8,*CELLS[kind]]]
    clear=~use.any((1,2))
    selected_ids=np.flatnonzero(raw[:,0])
    description=dict(pairs=len(set(selected_ids//8)),misses=int(miss[selected_ids].sum()),
         observed=labels(RECORD,raw.sum(axis=0)),clear=labels(RECORD,raw[clear].sum(axis=0)),
         bounds=labels(RECORD,lim.sum(axis=0)))
    return description,z


def table(y,flags,miss):
    cuts={}
    computed={}
    for kind in CELLS:
        cuts[kind],computed[kind]=summarize(y,kind,flags,miss)
    assert np.array_equal(computed["other"]+computed["also"],computed["any"])
    assert all((computed[k][:,0]<=computed[j][:,0]).all() for k,j in
               (("single","other"),("cross","single")))
    base,reverse,joint=y[:,0,4],y[:,0,0],y[:,0,8]
    matrix=[[int(((base==0)&(joint==i)&(reverse==j)).sum()) for j in (0,1)] for i in (0,1)]
    assert (matrix[1][0],matrix[1][1])==tuple(cuts[k]["observed"]["gain"] for k in ("other","also"))
    # If all five additional cells fail at both starts, each direct switch links the only
    # successful isolated controls in the two grids, apart from the chosen joint cell.
    unique=(y.sum(axis=2)==2).all(axis=1)
    for step in (2,-2):
        assert np.array_equal((computed["any"][:,3]==step)&unique,computed["cross"][:,3]==step)
    x=computed["other"][:,1:].reshape(-1,8,3).sum(axis=1)
    return dict(errors=matrix,cuts=cuts),x


def vote_summary(count,flags):
    out={}
    for kind in ("any","other","single","cross"):
        curves=[]
        options=[]
        for k in range(1,11):
            y=(count>=k).astype(np.int64)
            curves.append(points(y,kind))
            options.append(band(np.where(flags,-1,y),kind)[:,:4])
        z=np.array(curves)
        lim=np.array(options)
        assert (lim[:,:,:,0]<=z).all() and (lim[:,:,:,1]>=z).all()
        # Integer tenth-grades. These identities check eligibility at every threshold.
        assert np.array_equal(points(count,kind),z.sum(axis=0))
        assert np.array_equal(points(np.minimum(10,3*count),kind),3*z[:3].sum(axis=0)+z[3])
        def limits(values):
            def combine(a):
                return np.column_stack((a[:,:,0].min(0),a[:,:,1].max(0)))
            return dict(common=labels(TERMS,combine(values.sum(axis=1))),
                        request=labels(TERMS,np.array([combine(col) for col in values.transpose(1,0,2,3)]).sum(0)))
        levels=z.sum(axis=1)
        out[kind]=dict(cutoffs=[labels(TERMS,x) for x in levels],
                       fixed=limits(np.stack((z,z),axis=-1)),free=limits(lim))
        for metric in TERMS:
            a,b=out[kind]["free"]["request"][metric]
            c,d=out[kind]["free"]["common"][metric]
            assert a<=c<=d<=b
    return out


def analyze(root=h.DATA):
    extra=h.read(root/h.SUPPLEMENT)
    counts=h.read(root/v.FILE)
    rng=np.random.Generator(np.random.PCG64(SEED))
    out={}
    draws=[]
    keep=[]
    for dataset in h.DATASETS:
        terms=[]
        for key in dataset:
            g,f,m,votes=oriented(key,root,extra[key],counts.get(key))
            size=len(m)
            entry=out[key]=dict(n=size)
            for grade,y in g.items():
                a,x=table(y,f,m)
                entry[grade]=a
                terms.append(x)
                keep.append((a,x.sum(axis=0),size))
            if votes is not None:
                entry["votes"]=vote_summary(votes,f)
                assert entry["literal"]==entry["default"]
        draws.append(h.bootstrap(np.column_stack(terms),rng))
    deviations=np.column_stack(draws)
    assert deviations.shape==(100000,24)
    variances,c,below,equal=h.critical_value(deviations,h.ORDER)
    var=iter(variances)
    for z,s,n in keep:
        z["interval"]={k:h.estimate(y,n,next(var),c) for k,y in zip(RECORD[1:4],s,strict=True)}
    assert next(var,None) is None
    return dict(panels=out,bootstrap=dict(seed=SEED,contrasts=24,draws=h.DRAWS,order=h.ORDER,
                critical=float(c)**.5,below=below,equal=equal))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=h.DATA)
    print(json.dumps(analyze(p.parse_args().data),allow_nan=False,sort_keys=True))
