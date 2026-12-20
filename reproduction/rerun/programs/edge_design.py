"""Nine rules derived by fixed priority edits. No question or reference enters the masks."""
from itertools import product
from math import isfinite

RULES=('0','T','R')
POLICIES=tuple(x+y for x,y in product(RULES,repeat=2))


def setting(n):
    assert n in (384,768)
    k=288 if n==384 else 384
    sizes=[k//2,7*k//8,k//8]
    masks=[]
    for i,v in enumerate(sizes):
        for edit in (-1,0,1):
            masks.append([v,edit])
    rows=[]
    lookup=[]
    for target in (0,1):
        arms={}
        for a in ('B','M','O','C'):
            physical=a in 'OC'
            focal=7*k//8 if a in 'MO' else k//2
            q=[focal,k-focal][::1-2*target]
            m0=sizes[1+target] if physical else sizes[0]
            cells=[]
            for edit in (-1,target,1-target):
                idx=masks.index([m0,edit])
                row=[idx,*q]
                if row not in rows:rows.append(row)
                cells.append(rows.index(row))
            arms[a]=cells
        lookup.append(arms)
    assert len(rows)==21
    assert len(set(x[0] for x in rows))==9
    return dict(k=k,masks=masks,actions=rows,lookup=lookup)


def priorities(weights):
    n=len(weights[0])
    assert len(weights)==2 and all(len(w)==n and all(isfinite(x) and x>=0 for x in w) for w in weights)
    return [sorted(range(s*n,s*n+n),key=lambda x:(-w[x%n],x)) for s,w in enumerate(weights)]


def planned(weights):
    n=len(weights[0]);formula=setting(n)
    ranks=priorities(weights)
    masks=[]
    for m0,j in formula['masks']:
        entries=[]
        for s,v in enumerate((m0,formula['k']-m0)):
            p=ranks[s][:v]
            assert 0<v<n
            if j==s:p[-1]=ranks[s][v]
            entries.extend(p)
        masks.append(sorted(entries))
    assert len({tuple(x) for x in masks})==9
    return masks


def signature(y):
    return (tuple(y['tokens']),y['generated'],y['capped'],y['pred'])


def needs_check(answers,actions):
    # A sign difference in a class requires an answer change in at least one
    # of two crossed cells at matched neutral endpoints. No grades are used.
    for a,b in (('B','M'),('O','C')):
        groups={}
        for x,y in zip(actions[a],actions[b],strict=True):
            neutral=signature(answers[x])
            crossed=signature(answers[y])
            if groups.setdefault(neutral,crossed)!=crossed:return True
    return False


def required(outputs,formula,smoke=False):
    checks=[d for d,arms in enumerate(formula['lookup']) if smoke or needs_check(outputs,arms)]
    take=sorted({int(x) for d in checks for xs in formula['lookup'][d].values() for x in xs})
    ids=sorted({formula['actions'][x][0] for x in take})
    return dict(targets=checks,actions=take,masks=ids)
