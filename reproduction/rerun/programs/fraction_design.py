"""Four nested pruning fractions, two nominal totals. The selector operates outside this module."""
from math import isfinite
LEVELS=(1,2,3,4)
NAMES=('B','M','C','O')
def widths(n):
    assert n in (384,768)
    return tuple(n*f//4 for f in LEVELS)
def schedule(n,k):
    assert k in widths(n)
    sizes=[k//2,k*7//8,k//8]
    outputs=[];mapping={}
    for tag,total in (('native',k),('fixed',n)):
        maps=[]
        for d in (0,1):
            z={}
            for key in NAMES:
                row=1+d if key in ('C','O') else 0
                focal=7*total//8 if key in ('M','O') else total//2
                u=[focal,total-focal][::1-2*d]
                entry=[row]+u
                if entry not in outputs:outputs.append(entry)
                z[key]=outputs.index(entry)
            maps.append(z)
        mapping[tag]=maps
    assert len(outputs)==(7 if k==n else 14)
    anchors=[0,3,6]
    assert [outputs[t] for t in anchors]==[[i,x,k-x] for i,x in enumerate(sizes)]
    return dict(sizes=sizes,outputs=outputs,lookup=mapping,anchors=anchors)
def planner(weights):
    assert len(weights)==2
    n=len(weights[0]);ordinals=[]
    for side,a in enumerate(weights):
        assert len(a)==n and all(isfinite(w) and w>=0 for w in a)
        ordinals.append(sorted(range(side*n,(1+side)*n),key=lambda v:(-a[v%n],v)))
    plans=[]
    for k in widths(n):
        e=schedule(n,k)
        indices=[sorted(ordinals[0][:j]+ordinals[1][:k-j]) for j in e['sizes']]
        if plans:assert all(set(a)<set(b) for a,b in zip(plans[-1]['ids'],indices))
        plans.append(dict(level=k*4//n,k=k,ids=indices))
    return plans
def primary():
    effects=('O-B','M-C','M-B','C-B')
    cells=[f'n{i}.'+x for i in LEVELS for x in effects]
    cells.extend(f'f{i}.M-C' for i in LEVELS[:-1])
    cells.extend('n4-n1.'+x for x in effects[1:])
    cells.extend(('f4-f1.M-C','n3-n2.M-C'))
    assert len(set(cells))==len(cells)==24
    return tuple(cells)
SHARED=tuple(f'{p}{i}.M-C' for p,x in (('n',LEVELS),('f',LEVELS[:-1])) for i in x)
assert len(SHARED)==7 and set(SHARED)<=set(primary())
