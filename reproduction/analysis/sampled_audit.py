"""Replay a finite-table sign audit on paired answers in predeclared random orders."""
from dataclasses import asdict
from hashlib import sha256
from fractions import Fraction
from pathlib import Path
import argparse,json
import numpy as np
from controls.paired_sign import SignAudit,DIRECTIONS,STAKES
from . import receipt_rates as receipt
from . import geometric as geo
from . import pair_identity as identity

SETS=('rktrain3','rktrain7','zxtrain3','zxtrains')
COLS=('f1','n4')
SIZE=186
WIDTH=8
FAMILY=len(SETS)*len(COLS)
THRESHOLD=40*FAMILY
REPLAYS=20000
DEMO=261249
SEED=261250
GUARD=1.e-7


def corpus(folder=None,keys=SETS):
    panels=[]
    paths={}
    anchor=None
    sealed=None
    if len(set(keys))!=len(keys) or not keys or not set(keys)<=set(SETS):raise ValueError(keys)
    for key in keys:
        module=receipt if key.startswith('rk') else geo
        where=module.DATA if folder is None else folder/module.DATA.name
        path=where/(key+'.json.gz')
        paths[key]=sha256(path.read_bytes()).hexdigest()
        obj=module.read(path)
        assert obj['groups']==SIZE
        v=module.contrasts(obj,'score')[:,:2]*WIDTH
        assert np.array_equal(v,np.rint(v))
        panels.append(v.astype(np.int16))
        descriptors=identity.identifiers(obj)
        stamp=identity.verify(obj,folder)
        if sealed is None:sealed=stamp
        assert stamp==sealed
        if anchor is None:anchor=descriptors
        assert descriptors==anchor
        # Reconstruct integer counts directly in grade order.
        raw=np.asarray([r['score'] for r in obj['examples']])
        prediction=np.asarray([r[3] for r in descriptors])
        ids=np.arange(SIZE*WIDTH)
        for j,tag in enumerate(COLS):
            start=7*obj['rates'].index(tag) if module is receipt else obj['columns'].index(tag+'.B')
            diff=raw[ids,start+1+prediction]-raw[ids,start+3+prediction]
            assert np.array_equal(diff.reshape(SIZE,WIDTH).sum(1),v[:,j])
    return np.column_stack(panels),paths


def new_orders(size,n,seed):
    gen=np.random.Generator(np.random.PCG64(seed))
    return np.stack([gen.permutation(size) for _ in range(n)])


def exact(x,order,threshold=THRESHOLD):
    n,p=x.shape
    assert sorted(order)==list(range(n))
    result=[]
    for j in range(p):
        trial=SignAudit(n,WIDTH,FAMILY,Fraction(2*FAMILY,threshold))
        net=0
        done=None
        h=sha256()
        for t,i in enumerate(order,1):
            v=int(x[i,j])
            net+=v
            if done is None:
                done=trial.observe(v)
                row=(t,int(i),v,trial.net,trial.mixture(-1),trial.mixture(1))
                h.update((' '.join(map(str,row))+'\n').encode())
            if abs(net)>WIDTH*(n-t) or t==n:
                assert done and (net>0)-(net<0)==int(np.sign(x[:,j].sum()))
                break
        result.append(dict(**asdict(done),safe=t,trace=h.hexdigest()))
    return result


def vector(values,threshold=THRESHOLD,trace=False):
    """Batch of permutations x groups x columns. Only past and current scores determine each stop."""
    assert np.issubdtype(values.dtype,np.integer) and np.max(np.abs(values))<=WIDTH
    n=values.shape[1]
    z=values.astype(np.float64)
    post=z.cumsum(1)
    past=post-z
    remain=WIDTH*np.arange(n,0,-1)[None,:,None]
    certain=np.abs(post)>(remain-WIDTH)
    certain[:,-1,:]=True
    conservative=certain.argmax(1)
    use=np.abs(past)<remain
    delta=np.zeros_like(z)
    enabled=[]
    checks=[]
    near=np.zeros((len(values),values.shape[2]),dtype=bool)
    for d in DIRECTIONS:
        # ratio minus one, is zero when the conditional bound reaches an endpoint
        delta.fill(0)
        np.divide(d*(z*(remain/WIDTH)+past),remain-d*past,out=delta,where=use)
        assert delta.min()>=-1.000000000001
        mix=None
        for b in STAKES:
            walk=np.log1p(delta*(b/8.)).cumsum(1)
            mix=walk if mix is None else np.logaddexp(mix,walk)
        margin=mix-np.log(threshold*len(STAKES))
        enabled.append(margin>=0)
        if trace:checks.append(margin)
        near|=(np.abs(margin)<GUARD).any(1)
    neg,pos=enabled
    both=np.logical_or.accumulate(neg & pos,axis=1)
    crossing=(neg | pos) & ~both
    index=(certain | crossing).argmax(1)
    take=lambda a:np.take_along_axis(a,index[:,None,:],axis=1)[:,0,:]
    sign=np.where(index==conservative,np.sign(take(post)),np.where(take(pos),1,-1)).astype(np.int8)
    assert (index<=conservative).all()
    # Certify every borderline stream from the first observation with rational arithmetic.
    for i,j in zip(*np.nonzero(near),strict=True):
        fixed=exact(values[i,:,j:j+1],range(n),threshold)[0]
        assert fixed['safe']==conservative[i,j]+1
        index[i,j]=fixed['groups']-1
        sign[i,j]=fixed['sign']
    if trace:return index+1,sign,conservative+1,checks
    return index+1,sign,conservative+1


def simulate(x,n=REPLAYS,seed=SEED,batch=128):
    orders=new_orders(len(x),n,seed)
    chunks=[vector(x[orders[j:j+batch]]) for j in range(0,n,batch)]
    stop,sign,safe=[np.concatenate(a) for a in zip(*chunks)]
    return stop,sign,safe,sha256(orders.astype('<i8').tobytes()).hexdigest()


def demo(x):
    order=new_orders(len(x),1,DEMO)[0]
    runs=exact(x,order)
    stop,sign,safe,margins=vector(x[order][None,:,:],trace=True)
    for j,r in enumerate(runs):
        assert (r['groups'],r['sign'],r['safe'])==(stop[0,j],sign[0,j],safe[0,j])
        trial=SignAudit(len(x),WIDTH,FAMILY)
        for step,i in enumerate(order[:r['groups']]):
            trial.observe(int(x[i,j]))
            for d,margin in zip(DIRECTIONS,margins,strict=True):
                expected=np.log(float(trial.mixture(d)))-np.log(THRESHOLD)
                assert abs(expected-margin[0,step,j])<1.e-9
    return dict(seed=DEMO,order=order.tolist(),columns=runs)


def depths(x,limit):
    assert np.all((x>0)&(x<=limit))
    q=np.quantile(x,[.5,.9],method='inverted_cdf')
    return dict(mean=float(x.mean()),median=int(q[0]),q90=int(q[1]),before=int((x<limit).sum()),
                rate=float((x<limit).mean()),min=int(x.min()),max=int(x.max()),limit=limit)


def report(stop,sign,safe,truth):
    risky=sign!=truth
    cap=SIZE*stop.shape[1]
    return dict(wrong=int(np.any(risky,axis=1).sum()),
                columns=stop.shape[1],joint=depths(stop.max(1),SIZE),
                counts=depths(stop.sum(1),cap),deterministic_joint=depths(safe.max(1),SIZE),
                deterministic_counts=depths(safe.sum(1),cap))


def calculate(folder=None,keys=SETS):
    x,paths=corpus(folder,keys)
    assert x.shape==(SIZE,2*len(keys))
    count=x.sum(0)
    truth=np.sign(count)
    one=demo(x)
    stop,sign,safe,order=simulate(x)
    result={}
    for i,key in enumerate(keys):
        p=slice(2*i,2*i+2)
        z=report(stop[:,p],sign[:,p],safe[:,p],truth[p])
        for j,col in enumerate(COLS,2*i):
            u=slice(j,j+1)
            r=report(stop[:,u],sign[:,u],safe[:,u],truth[u])
            z[col]=dict(net=int(count[j]),sign=int(truth[j]),demo=one['columns'][j],
                        audit=r['joint'],deterministic=r['deterministic_joint'],wrong=r['wrong'])
        result[key]=z
    return dict(family=FAMILY,threshold=THRESHOLD,groups=SIZE,per_group=WIDTH,keys=list(keys),
                files=paths,simulations=REPLAYS,seed=SEED,orders=order,
                demonstration=one,panels=result,combined=report(stop,sign,safe,truth))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graded',type=Path)
    p.add_argument('--keys',nargs='+',choices=SETS,default=SETS)
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    q=calculate(args.graded,args.keys)
    if args.json:
        print(json.dumps(q,sort_keys=True,indent=2,allow_nan=False))
        return
    print('Panel, low net, high net, mean joint depth, median, p90, mean exact depth, erroneous audits')
    for k,z in q['panels'].items():
        print(k,z['f1']['net'],z['n4']['net'],round(z['joint']['mean'],2),z['joint']['median'],
              z['joint']['q90'],round(z['deterministic_joint']['mean'],2),z['wrong'])
    print('All columns',q['combined'])


if __name__=='__main__':main()

