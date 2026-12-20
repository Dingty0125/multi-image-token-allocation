"""Signed margins against the fixed per-question preview with free tied or capped grades."""
from fractions import Fraction as F
from collections import Counter
from itertools import product
from . import mix_inputs as src, mix_common as joint
from .mix_laws import mean,strata

FLAGS=('observed','first','any')


def readout(views,cell,flag):
    m,menu=cell.split('.')
    result=[]
    for u in range(119):
        rows=[]
        for offset in (1,2,3):
            bottom=top=F()
            for d in (0,1):
                qns=views[2*u+d]['questions']
                for i,q in enumerate(qns):
                    slot=q['small']
                    calls=q['readers'][m]['calls']
                    own,=calls[menu+str(slot)]
                    other,=calls[menu+str(1-slot)]
                    r=F(sum(qns[j]['large']!=slot for j in (i,i^offset)),2)
                    def box(t):
                        if flag=='observed' or not (t[3] or t[4 if flag=='first' else 5]):
                            return F(t[0]),F(t[0])
                        return F(),F(1)
                    a,b=box(own)
                    c,e=box(other)
                    bottom+=r*(c-b)/8
                    top+=r*(e-a)/8
            assert bottom<=top and (flag!='observed' or bottom==top)
            rows.append((bottom,-top))
        result.append(rows)
    return result


def constraints(views,flag):
    assert flag in FLAGS
    scores={}
    for m,menu in product(src.base.READERS,src.MENUS):
        key=m+'.'+menu
        vals=readout(views,key,flag)
        scores[key+'.over']=[[p[0] for p in row] for row in vals]
        scores[key+'.under']=[[p[1] for p in row] for row in vals]
    return scores


def reduce_binary(scores):
    rows=[]
    for k,t in scores.items():
        n=len(t)
        offset=[(a+b)/2 for _,a,b in t]
        d=[(q[0]-z)/n for q,z in zip(t,offset,strict=True)]
        zeros=[F()]*n
        rows.append((k,mean(offset),d+zeros if k.endswith('.over') else zeros+d))
    return rows


def discrete(scores,groups):
    """Obtain a finite proposal. Only the rational evaluation is evidence."""
    import numpy as np
    from scipy.optimize import milp,Bounds,LinearConstraint
    n=sum(map(len,groups))
    length=6*n+1
    eq=[]
    rhs=[]
    for i in range(n*2):
        r=np.zeros(length)
        r[i*3:i*3+3]=1
        eq.append(r)
        rhs.append(1.)
    for ids in groups:
        for w in (0,1):
            r=np.zeros(length)
            for i in ids:
                r[i*3+w]=1
                r[(n+i)*3+w]=-1
            eq.append(r)
            rhs.append(0.)
    obj=np.zeros(length)
    obj[-1]=-1.
    lower=np.r_[np.zeros(6*n),-n]
    upper=np.r_[np.ones(6*n),n]
    terms=[]
    for key,t in scores.items():
        r=np.zeros(length)
        start=0 if key.endswith('.over') else 3*n
        r[start:start+3*n]=-np.asarray(t,dtype=float).ravel()
        r[-1]=1.
        terms.append(r)
    result=milp(obj,integrality=np.r_[np.ones(6*n),0.],bounds=Bounds(lower,upper),
                constraints=[LinearConstraint(np.stack(eq),rhs,rhs),LinearConstraint(np.stack(terms),-np.inf,0.)],
                options=dict(node_limit=800,mip_rel_gap=.002))
    assert result.x is not None and (result.status in (0,1) or
        (result.status==4 and 'Solution limit reached' in result.message)),result.message
    matrix=result.x[:-1].reshape(2,n,3)
    assert np.max(abs(matrix-np.rint(matrix)))<1e-5
    return matrix.argmax(-1).tolist()


def inspect(scores,groups,vectors,seq):
    x,y=seq
    assert len(x)==len(y)==len(vectors) and set(x+y)<={0,1,2}
    for ids in groups:
        assert Counter(x[i] for i in ids)==Counter(y[i] for i in ids)
    def cycle(z):
        pairs=(((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2)))
        out=Counter()
        for i,w in enumerate(z):
            for a,b in product(range(2),repeat=2):
                out[vectors[i],w,pairs[w][0][a],pairs[w][1][b]]+=1
        return out
    assert cycle(x)==cycle(y)
    terms={}
    for name,t in scores.items():
        z=x if name.endswith('.over') else y
        terms[name]=mean(q[w] for q,w in zip(t,z,strict=True))
    worst=min(terms.values())
    return dict(sequence=seq,counts=[x.count(j) for j in range(3)],changing=sum(a!=b for a,b in zip(x,y,strict=True)),
                point={k:float(v) for k,v in terms.items()},exact=str(worst),achieved=float(worst))


def bound(scores,groups,weights,adjust):
    """A separating upper bound even with randomized, unequal mixed laws."""
    assert len(weights)==len(scores) and sum(weights.values())==1 and min(weights.values())>=0
    assert len(groups)==len(adjust)
    maximum=F()
    for ids,prices in zip(groups,adjust,strict=True):
        assert len(prices)==3
        for i in ids:
            for label,sign in (('.over',1),('.under',-1)):
                maximum+=max(sign*prices[t]+sum(weights[k]*v[i][t] for k,v in scores.items()
                    if k.endswith(label)) for t in range(3))
    return maximum/sum(map(len,groups))


def propose_bound(scores,groups):
    import numpy as np
    from scipy.optimize import linprog
    names=list(scores)
    n=sum(map(len,groups))
    count=len(names)
    base=count+3*len(groups)
    length=base+2*n
    equations=[]
    for j,ids in enumerate(groups):
        for i in ids:
            for b,(label,sign) in enumerate((('.over',1),('.under',-1))):
                for t in range(3):
                    z=np.zeros(length)
                    for h,k in enumerate(names):
                        if k.endswith(label):z[h]=float(scores[k][i][t])
                    z[count+3*j+t]=sign
                    z[base+b*n+i]=-1.
                    equations.append(z)
    objective=np.r_[np.zeros(base),np.ones(2*n)]
    normal=np.r_[np.ones(count),np.zeros(length-count)]
    box=[(0.,1.)]*count+[(0.,0.),(None,None),(None,None)]*len(groups)+[(None,None)]*(2*n)
    r=linprog(objective,A_ub=equations,b_ub=np.zeros(len(equations)),A_eq=normal[None,:],b_eq=[1.],bounds=box)
    assert r.success
    prices=[max(F(),F(float(t)).limit_denominator(10**8)) for t in r.x[:count]]
    weights={k:z/sum(prices) for k,z in zip(names,prices,strict=True)}
    adj=[[F(float(t)).limit_denominator(10**8) for t in row] for row in r.x[count:base].reshape(-1,3)]
    return dict(weights={k:str(v) for k,v in weights.items()},adjust=[list(map(str,v)) for v in adj])


def certify(scores,groups,proposal):
    weights={k:F(v) for k,v in proposal['weights'].items()}
    adjust=[list(map(F,v)) for v in proposal['adjust']]
    upper=bound(scores,groups,weights,adjust)
    return dict(proposal=proposal,upper=float(upper),exact=str(upper))


def report(root=src.DATA,frozen=None):
    assert __debug__
    views,_=src.base.read('window',root)
    labels,_=src.profiles(views)
    groups=strata(labels)
    result={}
    for flag in FLAGS:
        scores=constraints(views,flag)
        terms=reduce_binary(scores)
        row=result[flag]={}
        for spec in ('free','binary'):
            z=(joint.propose(groups,terms,None,spec=='binary') if frozen is None else frozen[flag][spec])
            x,y=joint.verify(groups,terms,z,spec)
            if spec=='binary':assert joint.balance(labels,x,y)['identical']
            row[spec]=z
        seq=discrete(scores,groups) if frozen is None else frozen[flag]['individual']['sequence']
        row['individual']=inspect(scores,groups,labels,seq)
        offer=propose_bound(scores,groups) if frozen is None else frozen[flag]['ceiling']['proposal']
        row['ceiling']=certify(scores,groups,offer)
        assert F(row['ceiling']['exact'])>=max(F(row['individual']['exact']),
            *(F(row[spec]['summary']['exact']) for spec in ('binary','free')))
    assert frozen is None or frozen==result
    return result


def main():
    from argparse import ArgumentParser
    from pathlib import Path
    import json
    if not __debug__:raise RuntimeError('enable assertions')
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=src.DATA)
    p.add_argument('--propose',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    frozen=None if args.propose else json.loads((args.data/'matched-ties.json').read_bytes())
    y=report(args.data,frozen)
    with args.out.open('x') as f:json.dump(y,f,allow_nan=False,separators=(',',':'))


if __name__=='__main__':main()
