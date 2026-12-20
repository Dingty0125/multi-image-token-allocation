"""Optional search for finite-table counterexamples. Requires SciPy. Never a selector."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from .retrieval import KEYS,dataset,weight_map,pairs,certify

def matrices(label):
    rows=dataset()[KEYS[0]]
    n=len(rows)
    sizes=Counter(r['group'] for r in rows)
    s=np.array([sizes[r['group']] for r in rows])
    g=np.array([r['annotated'] for r in rows])
    observed=np.array([r['annotated']!=r['slot'] for r in rows],float)
    inputs=np.array([r['input_group'] for r in rows])
    A=[];b=[]
    def add(mask):
        A.append(mask)
        b.append(float(mask@observed))
    for uid,cnt in Counter(inputs).items():
        if cnt>1:
            # Each of the three shared inputs has two opposite page labels.
            mask=inputs==uid
            assert cnt==2 and set(g[mask])=={0,1}
            add(mask*1.)
    if label=='menu':
        for size in sorted(set(s)):
            for y in (0,1):
                add(((size==s)&(g==y))*1.)
        outcomes=[('O-Wmax',field,k,'high') for field in ('score','strict') for k in ('component','row')]
    elif label=='joint':
        for size in sorted(set(s)):
            mask=(size==s)*1.
            add(mask)
            if size in (11,13,17):
                add(mask*g)
        # With 11, 13 and 17 fixed independently the other reciprocal sizes
        # have a common multiple of 2520. This imposes exact macro confusion
        # without large or fractional coefficients in the feasibility problem.
        add(g)
        z=np.where(np.isin(s,[11,13,17]),0.,2520*g/s)
        assert np.all(z==np.rint(z))
        add(z)
        outcomes=[(c,'score','component','observed') for c in ('C-M','O-Wmax')]
    else:
        raise KeyError(label)
    offsets=[];changes=[]
    for effect,field,w,cap in outcomes:
        scale=np.asarray(weight_map()[w],dtype=float)
        for key in KEYS:
            a=np.array(pairs(key,effect,field,cap),dtype=float)
            offsets.append(-(a[:,0]@scale))
            changes.append((a[:,0]-a[:,1])*scale)
    return g,np.array(A),np.asarray(b),np.asarray(offsets),np.array(changes)

def search(label,seconds):
    g,A,b,h,v=matrices(label)
    n=len(g)
    # Maximize the smallest margin as an efficient feasibility search.
    # Numerical optimization is followed by rational verification.
    constraints=LinearConstraint(np.vstack([np.c_[-v,np.ones(len(h))],np.c_[A,np.zeros(len(b))]]),
                    np.r_[np.full(len(h),-np.inf),b],np.r_[h,b])
    result=milp(np.r_[np.zeros(n),-1.],integrality=np.r_[np.ones(n),0.],
           bounds=Bounds(np.r_[np.zeros(n),-1.],np.ones(n+1)),constraints=constraints,
           options={'time_limit':seconds,'mip_rel_gap':.001})
    if result.x is None:
        raise ArithmeticError('no assignment obtained within the search budget')
    decision=(np.rint(result.x[:-1]).astype(int)^g).tolist()
    proof=certify(label,decision)
    print(label,'solver status',result.status,'verified margin in points',float(proof['minimum'])*100)
    return ''.join(str(i) for i in decision)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    p.add_argument('--seconds',type=float,default=40,help='search budget per feasibility problem')
    args=p.parse_args()
    results={label:search(label,args.seconds) for label in ('menu','joint')}
    with args.destination.open('x') as f:
        json.dump(results,f,indent=2,sort_keys=True)
        f.write('\n')

if __name__=='__main__':
    main()
