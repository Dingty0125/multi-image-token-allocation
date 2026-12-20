"""Optional integer witness generation using the twelve measured point margins only."""
from argparse import ArgumentParser
from fractions import Fraction as F
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from . import order_small as s


def search(book,k):
    choices=s.menus(book,k)
    # Identical point vectors are interchangeable for this objective. Resolve a tie
    # by the smaller change of directed-edge counts, then the stable table index.
    ids=[]
    for items in choices:
        group={}
        for j,(q,m) in enumerate(items):
            movement=sum(abs(q[a][b]-q[b][a]) for a,b in s.t.EDGES)
            group[m]=min((movement,j),group.get(m,(100,j)))
        ids.append(sorted(j for _,j in group.values()))
    width=sum(map(len,ids))+1
    fixed=np.zeros((len(book),width))
    margins=np.ones((12,width))
    p=0
    for i,indices in enumerate(ids):
        for j in indices:
            fixed[i,p]=1
            margins[:,p]=-np.array(choices[i][j][1],float)/len(book)
            p+=1
    obj=np.zeros(width)
    obj[-1]=-1
    bounds=[(0,1)]*p+[(None,None)]
    sol=linprog(obj,A_ub=margins,b_ub=np.zeros(12),A_eq=fixed,b_eq=np.ones(len(book)),
                bounds=bounds,method='highs-ds',options={'dual_feasibility_tolerance':1e-10,
                                                        'primal_feasibility_tolerance':1e-10})
    assert sol.success
    d=[max(0,round(-float(v)*10**12)) for v in sol.ineqlin.marginals]
    prices=[str(F(v,sum(d))) for v in d]
    def path(x):
        codes=[]
        a=0
        for items,indices in zip(choices,ids,strict=True):
            j=indices[np.argmax(x[a:a+len(indices)])]
            m=items[j][0]
            a+=len(indices)
            edges=[[i,h] for i,h in s.permutations(s.V,2) for _ in range(m[i][h])]
            codes.append(dict(index=j,X=edges,Y=[[h,i] for i,h in edges]))
        prop=dict(k=k,order=[list(z) for z in s.t.SIDES],lists=codes,prices=prices)
        result,_=s.verify(book,k,choices,prop)
        return result,prop
    best,prop=path(sol.x)
    assert float(best['high'])+1.e-8>=-sol.fun
    print(k,width,'rounded',float(best['low']),float(best['high']),flush=True)
    if best['high']>0 and best['low']<best['high']*F(9,10):
        # A constructive lower bound suffices. Stop at ninety percent of the LP upper target.
        hi=min(.9999999,float(best['high'])*.9)
        limits=Bounds(np.r_[np.zeros(p),-1],np.r_[np.ones(p),hi])
        cons=[LinearConstraint(fixed,1,1),LinearConstraint(margins,-np.inf,0)]
        alt=milp(obj,integrality=np.r_[np.ones(p),0],bounds=limits,constraints=cons,
                 options={'time_limit':90.0,'mip_rel_gap':.001})
        if alt.x is not None:
            val,candidate=path(alt.x)
            if val['low']>best['low']:best,prop=val,candidate
    print(k,best['verdict'],float(best['low']),float(best['high']),flush=True)
    return prop


def main():
    if not __debug__:raise RuntimeError('keep checks enabled')
    p=ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    book=s.t.read()
    result={str(k):search(book,k) for k in s.COUNTS}
    with args.output.open('x') as f:json.dump(result,f,separators=(',',':'))


if __name__=='__main__':main()
