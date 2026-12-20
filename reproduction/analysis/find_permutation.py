"""Search for a retrospective score permutation. The exact check is independent of SciPy."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import csc_matrix

from .find_assignments import matrices
from .retrieval import KEYS,dataset,real_slots,weight_map
from .permutation import ACTIONS,check,move_scores,source

def solve(seconds):
    # An error bit per record. The same routing decision applies to all three readers.
    rows,ids,_,_=source()
    g,A,b,_,_=matrices('menu')
    n=len(g)
    idx=np.array(ids)
    counts=Counter(ids)
    fixed=[i for i,k in enumerate(ids) if counts[k]>1]
    observed=(np.asarray(real_slots())!=g).astype(float)
    A=np.vstack([A,np.eye(n)[fixed]])
    b=np.r_[b,observed[fixed]]
    oriented=[]
    menus=[]
    main=[]
    for field in ['score','strict']:
        for unit in ('component','row'):
            weight=np.asarray(weight_map()[unit],float)
            for key in KEYS:
                data=dataset()[key]
                def o(i,d):
                    r=data[i]
                    j=0 if d else 8
                    return 1 if r['cap'][j] else r[field][j]
                oriented.append(weight[:,None]*np.array([[o(i,y),o(i,1-y)] for i,y in enumerate(g)]))
                menus.append(weight[:,None]*np.array([[0 if r['cap'][j] else r[field][j]
                                                      for j in ACTIONS] for r in data]))
                main.append(unit=='component')
    cost=np.asarray(oriented)
    val=np.asarray(menus)
    # A single hindsight menu action per *distinct input*. Use it for each reader,
    # each ANLS definition and each duplicate. Drop actions that are never better.
    choices={}
    offset=np.zeros(len(main))
    cols=[]
    pos={}
    for uid in sorted(counts):
        m=val[:,idx==uid,:].sum(1)
        keep=[j for j in range(len(ACTIONS)) if not any(
              np.all(m[:,i]>=m[:,j]) and (np.any(m[:,i]>m[:,j]) or i<j)
              for i in range(len(ACTIONS)))]
        choices[uid]=keep
        if len(keep)==1:
            offset+=m[:,keep[0]]
        else:
            for j in keep:
                pos[uid,j]=len(cols)
                cols.append(m[:,j])
    V=np.column_stack(cols)
    D=cost[:,:,0]-cost[:,:,1]
    groups=[uid for uid,c in choices.items() if len(c)>1]
    C=np.zeros((len(A)+len(groups),n+len(cols)))
    C[:len(A),:n]=A
    rhs=np.r_[b,np.ones(len(groups))]
    for t,uid in enumerate(groups):
        for j in choices[uid]:
            C[len(A)+t,n+pos[uid,j]]=1
    # Target 0.40 points on the common action under component weights.
    # Also require 0.90 points with the per-record maximum under both weights.
    R1=np.column_stack([D,V])[main]
    R2=np.column_stack([D,np.zeros_like(V)])
    h1=(cost[:,:,0].sum(1)-offset)[main]+.004
    h2=cost[:,:,0].sum(1)-val.max(2).sum(1)+.009
    constraint=LinearConstraint(csc_matrix(np.vstack([C,R1,R2])),
            np.r_[rhs,h1,h2],np.r_[rhs,np.full(len(h1)+len(h2),np.inf)])
    # Favor few changed decisions. Only feasibility is used in the argument.
    c=np.r_[1-2*observed,np.zeros(len(cols))]
    res=milp(c,integrality=np.ones(len(c)),bounds=Bounds(0,1),constraints=constraint,
             options={'time_limit':seconds,'mip_rel_gap':.001})
    if res.x is None:
        raise ArithmeticError('no feasible witness returned within the allotted budget')
    bits=np.rint(res.x).astype(int)
    decisions=(bits[:n]^g).tolist()
    menu=[]
    for uid in range(len(choices)):
        keep=choices[uid]
        if len(keep)>1:
            keep=[j for j in keep if bits[n+pos[uid,j]]]
        j,=keep
        menu.append(j)
    obj=dict(swap=move_scores(decisions),menu=menu)
    changed,records=check(obj)
    print('Verified',changed//2,'swaps. Maximum difference against a common menu action in points',
          max(float(t['common_high'])*100 for t in records if t['weight']=='component'))
    return obj

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    p.add_argument('--seconds',type=float,default=60.)
    a=p.parse_args()
    result=solve(a.seconds)
    with a.destination.open('x') as stream:
        json.dump(result,stream,separators=(',',':'))
        stream.write('\n')

if __name__=='__main__':
    main()
