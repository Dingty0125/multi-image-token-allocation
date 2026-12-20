"""Three equal total budgets, in post-merge decoder positions across all calls, and a dense control."""
from math import isfinite

METHODS=('B384','S384','B576','S576','L576','B768','S768','L768','dense')
CONTRASTS=(('S384','B384'),('S576','B576'),('S768','B768'),
           ('L576','B576'),('L768','B768'),('S576','L576'),('S768','L768'),('B768','dense'))
REPS=4


def procedure(name):
    if name not in METHODS:raise ValueError(name)
    if name=='dense':return 1536,0
    p={'S':192,'L':384,'B':0}[name[0]]
    k=int(name[1:])-p
    assert k in (192,384,576,768)
    return k,p


def priority(weights):
    assert len(weights)==2 and all(len(z)==768 and all(isfinite(t) and t>=0 for t in z) for z in weights)
    return [sorted(range(i*768,(i+1)*768),key=lambda j:(-z[j%768],j)) for i,z in enumerate(weights)]


def reader_ids(name,orders,chosen):
    k,p=procedure(name)
    if p:
        assert chosen in (0,1)
        counts=[7*k//8 if i==chosen else k//8 for i in range(2)]
    else:
        assert chosen is None
        if name=='dense':return None
        counts=[k//2,k//2]
    result=sorted(j for i,order in enumerate(orders) for j in order[:counts[i]])
    assert len(set(result))==len(result)==k
    return result


def permutations(i):
    assert 0<=i<32
    out=[]
    for t in (i,(i+4)%len(METHODS)):
        u=t%len(METHODS)
        order=list(METHODS[u:]+METHODS[:u])
        out.extend((order,order[::-1]))
    return out
