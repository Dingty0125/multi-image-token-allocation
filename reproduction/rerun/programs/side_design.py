"""Change the two physical quotas separately, fixing the assigned source sums."""
from itertools import product
from math import isfinite

POLICIES=('LL','HL','LH','HH')
BIASES=('even','target')


def sizes(n):
    assert n in (384,768)
    return {k:[7*n//(8 if k[0]=='H' else 32),n//(8 if k[1]=='H' else 32)] for k in POLICIES}


def formula(n,key):
    p=sizes(n)[key]
    amounts={'even':[n//2,n//2],'target':[7*n//8,n//8]}
    rows=[[j,*amounts[z][::1-2*j]] for j in (0,1) for z in BIASES]
    return dict(physical=p,actions=rows)


def build(weights):
    n=len(weights[0])
    assert len(weights)==2 and all(len(t)==n and all(isfinite(q) and q>=0 for q in t) for t in weights)
    ranks=[sorted(range(j*n,(j+1)*n),key=lambda i:(-w[i%n],i)) for j,w in enumerate(weights)]
    result=[]
    for tag in POLICIES:
        plan=formula(n,tag)
        sizes0=plan['physical']
        ids=[sorted(ranks[0][:a]+ranks[1][:b]) for a,b in (sizes0,sizes0[::-1])]
        assert all(len(u)==sum(sizes0) for u in ids)
        result.append(dict(name=tag,ids=ids,**plan))
    return result


def contrasts():
    keys=[a+'.'+effect for a in BIASES for effect in
          ('both','selected_low','other_low','selected_high','other_high',
           'interaction','selected_mean','other_mean')]
    keys.extend(['change.both','change.selected','change.other'])
    return keys
