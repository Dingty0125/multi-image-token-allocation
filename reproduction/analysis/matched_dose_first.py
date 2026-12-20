"""Descriptive first-token comparison. These summaries do not choose mixture weights."""
import argparse
import base64
import gzip
import json
from pathlib import Path
import numpy as np

UNIT = 10**12
EPS = 2e-13


def monitor(logs):
    assert logs.ndim==3 and logs.shape[1:]==(28,3) and np.isfinite(logs).all()
    # Scores in the first query on the O cache, total mass per key group.
    u = np.exp(logs.astype(np.float64)-logs.max(axis=2,keepdims=True))
    x = u/u.sum(axis=2,keepdims=True)
    assert np.all(x>=0) and np.allclose(x.sum(2),1.,rtol=0.,atol=1.e-15)
    p,q,t = np.moveaxis(x,-1,0)
    remaining=logs.copy()
    remaining[:,:,1]=-np.inf
    keep=np.exp(remaining-remaining.max(axis=2,keepdims=True))
    mask=keep/keep.sum(axis=2,keepdims=True)
    visual=np.exp(logs[:,:,:2]-logs[:,:,:2].max(axis=2,keepdims=True))
    condition=visual[:,:,0]/visual.sum(axis=2)
    direct = np.abs(mask-x).sum(axis=2)/2
    assert np.max(np.abs(direct-q))<EPS
    shifts = []
    for r in (8/7,4,36):
        weighted = u * np.array([r,1.,1.])
        new = weighted/weighted.sum(axis=2,keepdims=True)
        measured = np.abs(new-x).sum(axis=2)/2
        expected = (r-1)*p*(q+t)/(1+(r-1)*p)
        assert np.max(np.abs(measured-expected))<EPS
        assert np.max(np.abs(measured-q-((r-1)*p*t-q)/(1+(r-1)*p)))<EPS
        assert np.all(new[:,:,2]<=t+EPS) and np.all(mask[:,:,2]>=t-EPS)
        # The unique solution for r-fold relative odds with visual mass fixed.
        partner = 1/(1+(r-1)*condition)
        assert np.max(np.abs(r*partner*p+partner*q-p-q))<EPS
        shifts.append(expected)
    return np.stack((q,*shifts),axis=-1)


def signs(f, num):
    """Sign of boost TV minus D via log((r-1)*p*t/q), including tiny masses."""
    from decimal import Decimal, localcontext
    a,b,c=np.moveaxis(f,2,0)
    normalizer=np.logaddexp.reduce(f,axis=2)
    scale=max(1.,float(np.abs(f).max()))
    value=((a-b)+(c-normalizer))+np.log(num/7)
    decision=np.sign(value).astype(np.int64)
    # Large dynamic range can erase signs in a direct probability difference.
    # Resolve any near tie using exact dyadic log inputs and high precision.
    for i,j in zip(*np.nonzero(np.abs(value)<=64*np.finfo(float).eps*scale),strict=True):
        with localcontext() as ctx:
            ctx.prec=90
            ctx.Emax=999999999
            ctx.Emin=-ctx.Emax
            raw=[Decimal.from_float(float(x)) for x in f[i,j]]
            peak=max(raw)
            p,q,t=[(v-peak).exp() for v in raw]
            assert min(p,q,t)>0
            # (r-1)/1 = num/7. Equal logits at r=4 give exact equality.
            left=Decimal(num)*p*t
            right=Decimal(7)*q*(p+q+t)
            decision[i,j]=int(left>right)-int(left<right)
    return decision


def spread(v):
    # One sample in a headwise row means one comparison, not an IID draw.
    return dict(mean=float(np.mean(v)),quartiles=np.quantile(v,[.25,.5,.75]).tolist())


def compare(arr,signs_per_head=None):
    assert arr.shape[-1]==4
    d,u,v,w=arr.reshape(-1,4).T
    out={"D":spread(d),"n":int(d.size)}
    for name,col in (("U",u),("U4",v),("U36",w)):
        delta=d-col
        out[name]=spread(col)
        sign=-np.sign(delta) if signs_per_head is None else signs_per_head[name].reshape(-1)
        assert np.all((np.abs(delta)<EPS) | (sign==-np.sign(delta)))
        out["D-"+name]=dict(**spread(delta),D_larger=int((sign<0).sum()),equal=int((sign==0).sum()),
                            boost_larger=int((sign>0).sum()),boost_at_least_D=int((sign>=0).sum()),
                            rounded_zero_nonzero_sign=int(((delta==0)&(sign!=0)).sum()))
    return out


def collect(items,rows,artifact):
    assert set(artifact)=={"version","records"} and artifact["version"]=="first-28x3-v2"
    assert len(items)==len(rows)==len(artifact["records"])==4220
    first=[]
    for x,(patch,payload) in zip(items,artifact["records"],strict=True):
        assert patch==x["patch"]
        raw=base64.b64decode(payload,validate=True)
        assert len(raw)==672 and base64.b64encode(raw).decode("ascii")==payload
        first.append(np.frombuffer(raw,dtype="<f8").reshape(28,3))
    f=np.stack(first).astype(np.float64)
    local=monitor(f)
    signed={name:signs(f,n) for name,n in (("U",1),("U4",21),("U36",245))}
    logodds=f[:,:,0]-f[:,:,1]
    varies=np.ptp(logodds,axis=1)>0
    full=np.array([[r.dose[j] for j in (0,1,3,5)] for r in rows],dtype=np.float64)/UNIT
    out={}
    for panel in ("familiar","single","two","U","evaluation"):
        sel=np.array([r.panel!="familiar" if panel=="evaluation" else r.panel==panel for r in rows])
        fixed=np.array([r.error_fixed==1 for r in rows])
        out[panel]={}
        for name,gate in (("all",sel),("E",sel & fixed)):
            if not gate.any():
                out[panel][name]=None
                continue
            out[panel][name]=dict(first_head=compare(local[gate],{s:a[gate] for s,a in signed.items()}),
                                  first_request=compare(local[gate].mean(axis=1)),
                                  all_queries_request=compare(full[gate]),
                                  distinct_head_ratios=int(varies[gate].sum()),
                                  log_odds_range=spread(np.ptp(logodds[gate],axis=1)))
    return out


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    from . import matched_dose as effects
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    data=effects.read(args.data)
    artifact=json.loads(gzip.decompress((args.data/"matched_dose/first.json.gz").read_bytes()),
                        object_pairs_hook=effects.unique)
    print(json.dumps(collect(data,list(effects.rows(data)),artifact),indent=2,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
