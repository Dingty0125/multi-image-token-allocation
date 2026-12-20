"""Conserve physical sites, swap only an empirical quota, or impose common support in both displays."""
from observed_design import policy
import re
NAMES=('O','C','W','S','B','M','BW','BS','I','IM','V')
SITES=('D','E','I','V')
PLAIN=(0,4,8,10)
FLAGS=('page','pages','sheet','sheets','first','second','previous','next','top','bottom','left','right')
GAPS=('O','C','W','O-C','O-W','M-B','B','I','IM','Dense')
DELTA=('C-O','S-O','B-O','I-O','I-B','IM-I','I-V')
FAMILY=tuple('gap.'+k for k in GAPS)+tuple(z+'.'+k for z in ('avg','both') for k in DELTA)
assert len(set(FAMILY))==24
def flagged(q):
    words=set(re.findall(r'\b\w+\b',q.casefold()))
    return sorted(set(FLAGS)&words)
def paired_plan(score,visual,n):
    assert len(score)==len(visual)==2 and n%2==0
    k=n//2
    canonical=[[score[0][j*n+i]+score[1][(1-j)*n+i] for i in range(n)] for j in (0,1)]
    stable=[sorted(sorted(range(n),key=lambda i:(-v[i],i))[:k]) for v in canonical]
    obs=[policy(score[j],visual[::1-2*j],n) for j in range(2)]
    result=[]
    for f,z in enumerate(obs):
        invariant=[j*n+i for j in (0,1) for i in stable[j^f]]
        d,e,v=z['masks']
        masks=[d,e,invariant,v]
        ix=list(dict.fromkeys(map(tuple,masks)))
        rows=[ix.index(tuple(m)) for m in masks]
        q=z['quota'];o=n-obs[1-f]['quota'];avg=(o+q)/2
        choices=[[q,k,o,avg],[k,q,o,avg],[k,avg],[k]]
        plan=[[j,r,n-r] for j,col in zip(rows,choices,strict=True) for r in col]
        assert all(len(m)==n and m==sorted(set(m)) for m in masks)
        assert len(plan)==len(NAMES)
        for j,p in enumerate(PLAIN):
            assert plan[p]==[rows[j],sum(a<n for a in masks[j]),sum(a>=n for a in masks[j])]
        result.append(dict(q=q,other=o,count=z['count'],plans=plan,rows=rows,
                    masks=[list(t) for t in ix],original=z['original']))
    return result
