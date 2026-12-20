"""Fixed 384 sites per receipt. Numerators use the shared denominator 16."""
from fraction_design import planner
from math import isfinite

SHARES=(10,12,14,15)
LEVELS=('f1','n1','n4')
CAP=24
N=384


def sizes(k):
    assert k in (96,N)
    return [k//2]+[q*k//16 for p in SHARES for q in (p,16-p)]


def recipe(k):
    counts=sizes(k)
    actions=[]
    lookup={}
    for tag in (('n1','f1') if k==96 else ('n4',)):
        t=k if tag!='f1' else N
        base=len(actions)
        actions.append([0,t//2,t//2])
        rows=[]
        for j in range(1,9):
            first=counts[j]*t//k
            index=len(actions)
            actions.extend([[0,first,t-first],[j,t//2,t//2],[j,first,t-first]])
            rows.append(dict(B=base,M=index,C=index+1,O=index+2))
        lookup[tag]=[rows[i:i+2] for i in range(0,8,2)]
    anchors=[0]+[3*i for i in range(1,9)]
    assert [actions[j] for j in anchors]==[[i,k0,k-k0] for i,k0 in enumerate(counts)]
    assert len(set(map(tuple,actions)))==len(actions)==(50 if k==96 else 25)
    return dict(k=k,counts=counts,actions=actions,lookup=lookup,anchors=anchors)


def masks(weights,k):
    assert len(weights)==2
    assert all(len(w)==N and all(isfinite(y) and y>=0 for y in w) for w in weights)
    ranks=[sorted(range(i*N,(i+1)*N),key=lambda v:(-w[v%N],v)) for i,w in enumerate(weights)]
    inputs=[sorted(ranks[0][:m]+ranks[1][:k-m]) for m in sizes(k)]
    assert len(set(map(tuple,inputs)))==9 and all(len(ids)==k for ids in inputs)
    original=planner(weights)[0 if k==96 else 3]
    assert [inputs[j] for j in (0,5,6)]==original['ids']
    return inputs
