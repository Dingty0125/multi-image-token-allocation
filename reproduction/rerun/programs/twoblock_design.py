"""Portable, label-free decisions from head-averaged attention just before a physical cut."""
import math
STOP=2
POL=('O','C','W','S','B','M','BW','BS')
LABELS=('L0.final','L0.causal','L0.conditional','L1.final','L1.causal','L1.conditional')
GAPS=('O','C','W','B','M','O-C','O-W','M-B','O-M','C-B')
DELTA=('C-O','S-O','B-O','M-B','W-O')
FAMILY=tuple('gap.'+k for k in GAPS)+tuple(z+'.'+k for z in ('avg','both') for k in DELTA)
assert len(set(FAMILY))==20
def choices(scores,n):
    assert len(scores)==2*n and n>=4 and n%2==0 and all(math.isfinite(v) and v>=0 for v in scores)
    rank=sorted(range(2*n),key=lambda i:(-scores[i],i))
    top=sorted(rank[:n])
    a=sum(t<n for t in top)
    q=min(n-1,max(1,a))
    slots=[[j for j in rank if j//n==i] for i in (0,1)]
    fixed=lambda k:sorted(slots[0][:k]+slots[1][:n-k])
    direct=fixed(q)
    if a==q:assert top==direct
    return dict(q=q,unclipped=a,top=top,direct=direct,equal=fixed(n//2),
                ties=int(scores[rank[n-1]]==scores[rank[n]]))
def paired(scores,n):
    plan=[choices(s['L1.final'],n) for s in scores]
    assert len(plan)==2
    for j,v in enumerate(plan):
        q=v['q'];back=n-plan[1-j]['q'];m=(q+back)/2.;e=n//2
        ids=[v['direct'],v['equal']]
        unique=list(dict.fromkeys(map(tuple,ids)))
        code=[unique.index(tuple(x)) for x in ids]
        r=[[code[f],a,n-a] for f,totals in enumerate([[q,e,back,m],[e,q,back,m]]) for a in totals]
        v.update(masks=[list(x) for x in unique],rows=code,rules=r)
        assert len(v['rules'])==len(POL)
    return plan
