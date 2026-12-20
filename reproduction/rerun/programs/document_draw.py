"""Label-free document actions, inclusion weights, and one immutable probability sample."""
from fractions import Fraction as F
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

PANELS=('external','long')
MODES=('full','limited')
SIZES=dict(external=(121,475,5562,23459),long=(398,1918,4284,19213))
LIMITS=dict(full=15632,limited=9572)


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def shape(inputs):
    result={}
    for key in PANELS:
        row=inputs['rows'][key]
        z=result[key]=[[len(v['questions']),len(v['positions'])] for v in row]
        assert min(min(p) for p in z)>=2
        assert (len(z),sum(n for n,m in z),sum(m for n,m in z),sum(m*n for n,m in z))==SIZES[key]
    return result


def plan(sizes,shuffle):
    def shuffled(values):
        v=list(values)
        shuffle(v)
        return v
    return {k:[[[shuffled(j for j in range(n) if i!=j),shuffled(range(m))] for i in range(n)]
                   for n,m in sizes[k]] for k in PANELS}


def validate(sample,sizes):
    assert list(sorted(sample))==sorted(PANELS)
    for k in PANELS:
        for a,(n,m) in zip(sample[k],sizes[k],strict=True):
            assert len(a)==n
            for i,(donors,slots) in enumerate(a):
                assert sorted(donors)==[j for j in range(n) if j!=i]
                assert sorted(slots)==list(range(m))
                assert all(type(x) is int for x in donors+slots)
    return digest(sample)


def assign(h,m,perms,mode):
    """h is the actual chosen slot per question. No answer or target is an argument."""
    assert mode in MODES and len(perms)==len(h)>=2
    assert m>=2 and all(type(t) is int and 0<=t<m for t in h)
    n=len(h)
    result=[]
    for i,(donors,slots) in enumerate(perms):
        assert sorted(slots)==list(range(m))
        assert sorted(donors)==[j for j in range(n) if j!=i]
        covered={0,h[i]}
        if mode=='full':covered.update(h)
        other=Counter(h[j] for j in donors if h[j] in covered)
        rest=[j for j in donors if h[j] not in covered]
        if rest:
            assert mode=='limited'
            t=h[rest[0]]
            other[t]=len(rest)
            covered.add(t)
        assert sum(other.values())==n-1
        assert other[h[i]]==h.count(h[i])-1
        blind=Counter({s:1 for s in covered})
        extra=next((s for s in slots if s not in covered),None)
        if extra is not None:blind[extra]=m-len(covered)
        assert sum(blind.values())==m
        assert (extra is None)==(m==len(covered))
        cols=sorted(blind)
        assert set(other)<=set(cols)
        assert len(cols)<=min(m,4 if mode=='limited' else n+2)
        co=[int(k==h[i]) for k in cols]
        f=[int(k==0) for k in cols]
        assert sum(f)==sum(co)==1
        result.append(dict(cols=cols,C=co,O=[other[s] for s in cols],Z=[blind[s] for s in cols],F=f,
                           ref_mass=m-len(covered),borrow_mass=len(rest)))
    return result


def weights(row,n,m):
    assert 2<=n and 2<=m
    cols=row['cols']
    assert len(cols)>0
    z={k:[F(v,d) for v in row[k]] for k,d in [('C',1),('O',n-1),('Z',m),('F',1)]}
    z['Share']=[(v+(n-1)*w)/n for v,w in zip(z['C'],z['O'],strict=True)]
    assert all(len(x)==len(cols) and sum(x)==1 and min(x)>=0 for x in z.values())
    return z
