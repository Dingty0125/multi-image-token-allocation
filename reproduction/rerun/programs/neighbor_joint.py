"""Compose independently observed masks into four fixed priority permutations."""
from itertools import product

from neighbor_design import N,K,T,KSET,mask,candidates,options


def picked(g,key,proposal):
    style,side,k=key
    pool=candidates(g,style,side,k,proposal['unit'])
    assert proposal['options'][0]!=proposal['options'][1]
    values=[pool[t] for t in proposal['options']]
    assert all(len(v[T])==k and len(v[1-T])==K-k for v in values)
    return [[set(v[z]) for v in values] for z in (0,1)]


def arrangement(selected):
    """Existence of a nested common order with just the specified two adjacent swaps."""
    sections=[]
    for side in (0,1):
        a,b=[selected[i][side] for i in ([0,1] if side==T else [1,0])]
        short=set.union(*a)
        common=set.intersection(*b)
        if not short<=common:
            return None
        parts=[]
        for u,v in (a,b):
            if u==v:
                parts.append([])
            else:
                assert len(u-v)==len(v-u)==1
                parts.append([next(iter(u-v)),next(iter(v-u))])
        sections.append((sorted(set.intersection(*a)),parts[0],sorted(common-short),
                          parts[1],sorted(set(range(N))-set.union(*b))))
    perms={}
    for x,y in product((0,1),repeat=2):
        z=[]
        for s,(first,low,middle,high,end) in enumerate(sections):
            i,j=(x,y) if s==T else (y,x)
            row=first+low[::1-2*i]+middle+high[::1-2*j]+end
            assert sorted(row)==list(range(N))
            z.append(row)
        perms[str(x)+str(y)]=z
    return perms


def certify(perms,side):
    assert len(side)==2
    for policy,rows in perms.items():
        assert len(policy)==2 and set(policy)<={'0','1'}
        assert all(sorted(row)==list(range(N)) for row in rows)
        base=[row.copy() for row in perms['00']]
        for k,j,b in zip(KSET,side,policy,strict=True):
            pos=k if j==T else K-k
            if b=='1':
                base[j][pos-1:pos+1]=base[j][pos-1:pos+1][::-1]
        assert base==rows
    for k in range(K+1):
        original=mask(perms['00'],k,0)
        other=mask(perms['11'],k,0)
        assert len(set(original)^set(other))==2*int(k in KSET)
        for u,v in perms.items():
            changed=k in KSET and u[KSET.index(k)]=='1'
            assert mask(v,k,0)==(other if changed else original)


def compose(trials,g):
    opts=options(trials,(0,1))
    records=[[dict(key=list(t),proposal=v) for t,s in opts.items() if t[-1]==k for v in s] for k in KSET]
    compatible=positive=iconic=robust_iconic=0
    strongest=None
    criteria=None
    for p,q in product(*records):
        selected=[picked(g,o['key'],o['proposal']) for o in (p,q)]
        perms=arrangement(selected)
        if perms is None:
            continue
        compatible+=1
        m=min(p['proposal']['minimum'],q['proposal']['minimum'])
        both=p['proposal']['ordinary_switch'] and q['proposal']['ordinary_switch']
        weight=p['proposal']['total']+q['proposal']['total']
        positive+=int(m>0)
        iconic+=int(both)
        robust_iconic+=int(m>0 and both)
        rating=(m,both,weight)
        if criteria is None or rating>criteria:
            criteria=rating
            side=[o['key'][1] for o in (p,q)]
            certify(perms,side)
            strongest=dict(short=p,long=q,sides=side,minimum=m,ordinary_switch=both,
                           total=weight,permutations=perms)
    return dict(cartesian=len(records[0])*len(records[1]),counts=list(map(len,records)),
                compatible=compatible,positive=positive,improves=iconic,positive_improves=robust_iconic,
                choice=strongest)
