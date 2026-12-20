"""Linked photograph readings under two onset rules on the same 18-row execution."""
import argparse
from functools import lru_cache
from fractions import Fraction
import gzip
import math
from itertools import product
import json
from pathlib import Path

import numpy as np

DATA=Path(__file__).resolve().parents[1]/"data"
PANEL={"fmseen7":("familiar",136,8),"fmnew7":("single",157,4)}
CELLS=("neither","C","M","both")
ARMS=("B","O","MP","CP","MQ","CQ")
LEVELS=("P","Q","delta")
DIRS=np.array([[4,8,5,7,14,16,0],[4,0,3,1,12,10,8]])
HISTORY=("pred","generated","capped","margin","first","score")
LAYOUT=HISTORY+("tokens","gaps","tie","first_logits")
FIELDS=("score","votes","length","cap","first","tie")
SEED,DRAWS,ORDER=261419,100000,95000


def orient(x,slot):
    """Collect the six distinct grades, plus O in the opposite direction."""
    x=np.asarray(x)
    slot=np.asarray(slot)
    assert x.shape==(len(slot),18) and slot.dtype.kind in "iu" and np.isin(slot,[0,1]).all()
    assert np.array_equal(x[:,0:9:4],x[:,9::4])
    picked=np.take_along_axis(x,DIRS[slot],axis=1)
    return picked[:,:6],picked[:,6]


def choice(values,negative):
    a,b=np.asarray(values).T
    return np.where(negative,b<a,b>a).astype(np.int64)


def binary(x):
    return x.dtype.kind in "iu" and np.isin(x,[0,1]).all()


def grades(rows,run,slot):
    assert len(rows) and all(set(r[run])==set(FIELDS) for r in rows)
    d={k:np.array([r[run][k] for r in rows]) for k in FIELDS}
    assert all(x.shape==(len(rows),18) and x.dtype.kind in "iu" for x in d.values())
    assert all(binary(d[k]) for k in ("score","first","tie","cap"))
    assert np.isin(d["votes"],np.arange(11)).all()
    assert np.isin(d["length"],np.arange(1,25)).all()
    assert (d["cap"]*24<=d["length"]).all() and (d["first"]<=d["tie"]).all()
    assert (d["score"]*5<=d["votes"]).all()
    a={k:orient(x,slot)[0] for k,x in d.items()}
    return d,a


def compare(rows,field,one,two,slot):
    keys=HISTORY if field=="history_diff" else LAYOUT
    assert all(set(r[field])==set(keys) for r in rows)
    d={k:np.array([r[field][k] for r in rows]) for k in keys}
    assert all(binary(x) and x.shape==(len(rows),18) for x in d.values())
    assert np.array_equal(one["score"]!=two["score"],d["score"])
    assert (d["score"]<=d["pred"]).all() and (d["first"]<=d["margin"]).all()
    if field=="layout_diff":
        for a,b in (("length","generated"),("cap","capped"),("first","first"),("tie","tie")):
            assert np.array_equal(one[a]!=two[a],d[b])
        assert (d["generated"]<=d["tokens"]).all() and (d["tie"]<=d["gaps"]).all()
        assert (d["margin"]<=d["first_logits"]).all()
        assert (d["pred"]<=d["tokens"]).all() and (d["capped"]<=d["tokens"]).all()
        assert ((one["votes"]!=two["votes"])<=d["pred"]).all()
    return dict(readings=18*len(rows),logical=6*len(rows),
        flags={k:int(x.sum()) for k,x in d.items()},
        selected={k:int(orient(x,slot)[0].sum()) for k,x in d.items()},
        nonunit={k:int(x[:,[1,2,3,5,6,7,10,11,12,14,15,16]].sum()) for k,x in d.items()},
        requests={k:int(np.any(x,axis=1).sum()) for k,x in d.items()})


def read(root,key):
    panel,n,m=PANEL[key]
    obj=json.loads(gzip.decompress((root/"photo_match"/(key+".json.gz")).read_bytes()))
    assert (obj["name"],obj["panel"],obj["blocks"])==(key,panel,n)
    tier=obj["exchange"]
    assert tier in ("all","subset")
    rows=obj["examples"]
    assert len(rows)==n*m
    def col(k):return np.array([r[k] for r in rows])
    g,d,j=map(col,("group","display","iteration"))
    assert np.array_equal(g,np.repeat(np.arange(n),m))
    assert np.array_equal(d,np.tile(np.repeat([0,1],m//2),n))
    assert np.array_equal(j,np.tile(np.arange(m//2),2*n))
    swap,slot,truth,repeat=map(col,("swapped","slot","annotated","repeated"))
    assert all(binary(a) for a in (swap,slot,truth,repeat))
    assert swap.sum()==(n//2)*m and np.array_equal(swap,swap[::m][g])
    assert repeat.sum()==(3*m if panel=="familiar" else 0) and np.array_equal(repeat,repeat[::m][g])
    owner=truth^d^(j%2)
    if panel=="familiar":assert np.array_equal(owner,j//2)
    else:assert np.array_equal(owner,owner[::m][g]) and owner.sum()==73*m
    base,fresh=map(col,("preview","fresh"))
    for scores in (base,fresh):
        assert scores.shape==(n*m,2) and np.isfinite(scores).all()
        assert np.array_equal(scores[::2],scores[1::2])
    if panel=="single":assert np.array_equal(base,fresh)
    assert np.array_equal(slot,choice(base,j%2))
    shared=np.array(["exchange" in r for r in rows])
    assert np.array_equal(shared,shared[::m][g]) and shared.sum()==(n if tier=="all" else 16)*m
    for r,t in zip(rows,shared,strict=True):
        fields={"group","display","iteration","swapped","repeated","slot","annotated","preview","fresh","primary"}
        if t:fields.update(["exchange","layout_diff"])
        if panel=="familiar":fields.update(["previous","history_diff"])
        assert set(r)==fields
    return rows,g,d,j,owner,swap,slot,truth,repeat,base,fresh,shared,tier


def terms(z):
    z=np.asarray(z)
    assert z.ndim==2 and z.shape[1]==6 and binary(z)
    b,o,mp,cp,mq,cq=z.astype(np.int64).T
    gain=(1-b)*o
    p=gain*(mp-cp)
    q=gain*(mq-cq)
    return np.column_stack([gain,p,q,q-p])


def count(x):return int(np.count_nonzero(x))


def membership(before,after):
    x=terms(before)[:,0].astype(bool)
    y=terms(after)[:,0].astype(bool)
    return dict(retained=count(x&y),lost=count(x&~y),added=count(~x&y),other=count(~x&~y))


def detail(z,group):
    """All totals are counts. Points always use all requests in the indicated panel."""
    assert len(z)==len(group)
    g,p,q,d=terms(z).T
    ids=g.astype(bool)
    mp,cp,mq,cq=z[:,2:].astype(np.int64).T
    i,j=2*mp+cp,2*mq+cq
    mat=np.bincount(4*i[ids]+j[ids],minlength=16).reshape(4,4)
    moves=ids&(i!=j)
    f=ids&(i==1)&(j==2)
    r=ids&(i==2)&(j==1)
    net=2*(count(f)-count(r))
    residual=int(d.sum())-net
    assert mat.sum()==g.sum() and mat.sum()-np.trace(mat)==count(moves)
    assert net==2*(mat[1,2]-mat[2,1])
    assert count(moves)>=count(f)+count(r)+abs(residual)
    sign=np.array([0,-1,1,0])
    assert sign@mat.sum(axis=1)==p.sum() and sign@mat.sum(axis=0)==q.sum()
    totals=dict(zip(LEVELS,[int(x.sum()) for x in (p,q,d)],strict=True))
    wins=dict(zip(ARMS,z.sum(axis=0).tolist(),strict=True))
    ordinary=dict(P=int((mp-cp).sum()),Q=int((mq-cq).sum()))
    ordinary.update(delta=ordinary["Q"]-ordinary["P"])
    def groups(mask):return len(np.unique(group[mask]))
    def points(k):return 100*k/len(z) if len(z) else None
    return dict(records=len(z),pairs=len(np.unique(group)),gain=count(ids),gain_pairs=groups(ids),
        recovered=dict(zip(ARMS[2:],z[ids,2:].sum(axis=0).tolist(),strict=True)),
        success=wins,ordinary=ordinary,outside={k:ordinary[k]-v for k,v in totals.items()},
        counts=totals,points={k:points(v) for k,v in totals.items()},
        per_gain={k:(100*v/count(ids) if ids.any() else None) for k,v in totals.items()},
        matrix=mat.tolist(),movement=count(moves),moving_pairs=groups(moves),
        forward=count(f),reverse=count(r),direct=net,residual=residual,
        forward_pairs=groups(f),reverse_pairs=groups(r),
        other_moves=count(moves)-count(f)-count(r))


@lru_cache(None)
def limits(pattern):
    """At most 64 assignments. A negative entry is free. B and O each appear once."""
    possible=list(product(*[(0,1) if v<0 else (v,) for v in pattern]))
    vals=terms(possible)
    return np.column_stack([vals.min(axis=0),vals.max(axis=0)])


def freedom(z,marked,group):
    assert marked.dtype.kind=="b" and z.shape==marked.shape
    xyz=np.where(marked,-1,z.astype(np.int64))
    e=np.array([limits(tuple(row)) for row in xyz.tolist()])
    assert (e[:,:,0]<=terms(z)).all() and (terms(z)<=e[:,:,1]).all()
    hit=marked.any(axis=1)
    names=("gain",*LEVELS)
    return dict(calls=count(marked),requests=count(hit),pairs=len(np.unique(group[hit])),
        per_arm=dict(zip(ARMS,marked.sum(axis=0).tolist(),strict=True)),
        bounds=dict(zip(names,e.sum(axis=0).tolist(),strict=True)),
        clear=detail(z[~hit],group[~hit]))


def judge(result):
    p,q,d=[result[k] for k in LEVELS]
    def sign(term):
        if term["low"] is None:return None
        return 1 if term["low"]>0 else -1 if term["high"]<0 else 0
    a,b,c=map(sign,(p,q,d))
    return dict(P=a,Q=b,delta=c,reversal=(a,b,c)==(-1,1,1),toward_M=c==1)


def simultaneous(panels,draws=DRAWS,order=ORDER,seed=SEED):
    """Use exact squared ratios for ordering and strict tests at zero.

    The locked pair contributions are half-integer points. Within a panel divide
    each sum by 2*n to obtain points. The common factor draws*(draws-1) in the
    sample variance cancels when ranking the squared standardized deviations.
    """
    rng=np.random.default_rng(seed)
    assert isinstance(rng.bit_generator,np.random.PCG64)
    assert 1<order<=draws
    centers=[];spread=[];scales=[];sizes=[];deviations=[]
    for table in panels:
        n,c=table.shape
        assert n>1 and c==3 and np.isfinite(table).all()
        integers=(2*table).astype(np.int64)
        assert np.array_equal(integers,2*table) and np.max(abs(integers))<=400
        sizes.append(n)
        sums=integers.sum(axis=0)
        centers.extend(sums.tolist())
        scales.extend([2*n]*3)
        dev=np.empty((draws,3),dtype=np.int64)
        for start in range(0,draws,1000):
            k=min(draws-start,1000)
            ids=rng.integers(n,size=(k,n),dtype=np.int64)
            dev[start:start+k]=integers[ids].sum(axis=1)-sums
        for col,x in zip(integers.T,dev.T,strict=True):
            values=x.tolist()
            # Python integer arithmetic, including the products before cancellation.
            s=draws*sum(v*v for v in values)-sum(values)**2
            assert (s>0)==bool(np.ptp(col))
            spread.append(s)
            deviations.append(abs(x))
    # Rank distinct rational values once. Ties remain ties across columns.
    catalogs=[]
    for x,s in zip(deviations,spread,strict=True):
        if s:
            u,inv=np.unique(x,return_inverse=True)
            catalogs.append(([Fraction(d*d,s) for d in u.tolist()],inv))
    critical=maximum=None
    correction=draws*(draws-1)
    if catalogs:
        values=sorted({r for ranks,_ in catalogs for r in ranks})
        ranks={r:i for i,r in enumerate(values)}
        maxima=np.zeros(draws,dtype=np.int64)
        for ratios,inv in catalogs:
            np.maximum(maxima,np.array([ranks[r] for r in ratios])[inv],out=maxima)
        maximum=values[np.partition(maxima,order-1)[order-1]]
        critical=math.sqrt(maximum*correction)
    terms_=[]
    for v,s,scale in zip(centers,spread,scales,strict=True):
        row=dict(value=v/scale,se=None,low=None,high=None)
        if s:
            square=maximum*s
            radius=math.sqrt(square)
            # Rationalize the endpoint nearer zero, even for an exact zero.
            far=(abs(v)+radius)/scale
            near=float(v*v-square)/(abs(v)+radius)/scale if far else 0.
            low,high=(near,far) if v>=0 else (-far,-near)
            row.update(se=math.sqrt(s/correction)/scale,low=low,high=high)
        terms_.append(row)
    return terms_,dict(seed=seed,draws=draws,order=order,pairs=sizes,contrasts=len(centers),
                       calibrated=len(catalogs),critical=critical)


def panel(root,key):
    rows,g,d,j,owner,swap,slot,truth,repeat,base,fresh,shared,tier=read(root,key)
    title,n,m=PANEL[key]
    main,a=grades(rows,"primary",slot)
    score=a["score"]
    shifted=choice(fresh,j%2)
    miss=slot!=truth
    fx=orient(main["score"],shifted)[0]
    def subset(w):return detail(score[w],g[w])
    def preview(u,s):
        return dict(misses=count(u!=truth),ties=count(s[:,0]==s[:,1]),second=count(u),
                    wrong_by_display=[count((u!=truth)&(d==i)) for i in (0,1)])
    preview_info=dict(locked=preview(slot,base),fresh=preview(shifted,fresh),
        changed_requests=count(np.any(fresh!=base,axis=1)),changed_slots=count(slot!=shifted),
        max_diff=float(np.max(abs(fresh-base))),rescored=detail(fx,g),membership=membership(score,fx))
    paired=detail(score,g)
    checked=[r for r in rows if "exchange" in r]
    crossed,e=grades(checked,"exchange",slot[shared])
    exchange=compare(checked,"layout_diff",{k:x[shared] for k,x in main.items()},crossed,slot[shared])
    exchange.update(scope=tier,main=subset(shared),repeat=detail(e["score"],g[shared]),
                    membership=membership(score[shared],e["score"]))
    flag={}
    masks={k:x.astype(bool) for k,x in a.items() if k in ("first","tie","cap")}
    for k in ("first","tie"):
        flag[k]=freedom(score,masks[k]|masks["cap"],g)
    for k,x in masks.items():
        flag[k+"_only"]=dict(calls=count(x),requests=count(x.any(axis=1)),
                              pairs=len(np.unique(g[x.any(axis=1)])))
    votes=[]
    for k in range(1,11):
        v=(a["votes"]>=k).astype(np.int64)
        votes.append(dict(minimum=k,membership=membership(score,v),graded=detail(v,g),
                          bounds=freedom(v,masks["tie"]|masks["cap"],g)["bounds"]))
    opposite=orient(main["score"],slot)[1]
    stricter=score.copy()
    stricter[:,0]=np.maximum(stricter[:,0],opposite)
    report=dict(panel=title,primary=paired,preview=preview_info,exchange=exchange,
                flags=flag,votes=votes,exclude_opposite=detail(stricter,g))
    for field,index in (("display",d),("negative",j%2),("owner",owner),("miss",miss),
                        ("layout",swap),("target",truth)):
        report[field]=[subset(index==i) for i in range(2)]
        left,right=report[field]
        assert left["records"]+right["records"]==paired["records"]
        assert np.array_equal(np.array(left["matrix"])+right["matrix"],paired["matrix"])
    if title=="familiar":
        prev=np.array([r["previous"] for r in rows])
        assert binary(prev)
        old=orient(prev,slot)[0]
        historical=compare(rows,"history_diff",main,dict(score=prev),slot)
        historical.update(previous=detail(old,g),membership=membership(old,score))
        report.update(previous=historical,unique_base=subset(repeat==0))
    cluster=100*terms(score)[:,1:].reshape(n,m,3).mean(axis=1)
    assert np.allclose(cluster.mean(axis=0),list(paired["points"].values()),atol=1.e-12,rtol=0)
    return report,cluster


def analyze(root=DATA):
    reports={};data=[]
    for key in PANEL:
        reports[key],table=panel(root,key)
        data.append(table)
    assert len({r["exchange"]["scope"] for r in reports.values()})==1
    terms_,bootstrap=simultaneous(data)
    assert len(terms_)==6
    for i,r in enumerate(reports.values()):
        estimates=dict(zip(LEVELS,terms_[3*i:3*i+3],strict=True))
        r.update(interval=estimates,decision=judge(estimates))
    return dict(labels=list(CELLS),arms=list(ARMS),bootstrap=bootstrap,panels=reports,
                both=all(r["decision"]["reversal"] for r in reports.values()))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    print(json.dumps(analyze(p.parse_args().data),allow_nan=False,sort_keys=True))
