"""Separate post-failure check of the recorded development ranks at all batch widths."""
import argparse
import json
import math
from pathlib import Path
from . import document_scores as src
from .inputs import MODULES

MOVED=([16,17],[10,11,16,17])
ORDERED=([7,6,0,8,5],[0,3,5,4,2])


def design(n,b):
    # Independent construction of the permutation cycle and the alternating neighbors.
    cycle=[*range(1,n,2),*range(0,n,2)]
    assert len(cycle)==n and n in (9,19)
    first=[(cycle+cycle)[i:i+b] for i in range(n)]
    second=[[(i+t)%n for t in (0,-1,1,-2)[:b]] for i in range(n)]
    for group in (first,second):
        for col in zip(*group,strict=True):assert sorted(col)==list(range(n))
        assert all(len(set(row))==b for row in group)
    return first+second


def rows(batch,order,length):
    assert batch['order']==order
    for i,y,z in zip(order,batch['scores'],batch['logp'],strict=True):
        assert len(z)==length and all(math.isfinite(v) and v<=1e-6 for v in z)
        m=math.fsum(z)/length
        assert math.isclose(y,m,rel_tol=5e-6,abs_tol=6e-6)
        yield i,(y,z)


def panel(ref,probe,i):
    n=len(ref['pixels'])
    assert n==(19,9)[i] and probe['panel']==ref['panel']==src.ORDER[i]
    assert probe['visual']==src.d.digest(ref['visual']) and probe['ids']==ref['ids']
    old,=ref['queries']
    assert probe['question']==old['visible']
    length=old['visible']['words']
    native=old['original']
    paths=old['checks']
    t=src.controls(old)
    assert t['top']==ORDERED[i][0]
    for name in ('single','reverse','other'):
        assert src.ranking(paths[name])[:5]==ORDERED[i]
        assert t['comparisons'][name]['moved']==(
            MOVED[int(name=='reverse')] if not i and name!='other' else [])
    assert native['rank'][:5]==ORDERED[i]
    assert src.ranking(paths['other'])==native['rank']
    flat=src.unpack(old['f32'],n*length)
    basis={}
    counted=0
    for b,group in zip(range(1,5),probe['groups'],strict=True):
        assert group['size']==b
        for j,call in enumerate(group['copies']):
            assert j<n
            for k,entry in rows(call,[j]*b,length):
                assert entry==basis.setdefault((b,k),entry)
                counted+=1
        assert len(group['copies'])==n
        for call,want in zip(group['other'],design(n,b),strict=True):
            for k,entry in rows(call,want,length):
                assert entry==basis[b,k]
                counted+=1
    assert len(basis)==4*n and counted==30*n
    for rev,call in zip((False,True),probe['explicit'],strict=True):
        order=list(range(n))[::(-1 if rev else 1)]
        computed={}
        for p,(k,entry) in enumerate(rows(call,order,length)):
            b=min(4,n-p//4*4)
            assert entry==basis[b,k]
            assert entry[0]==(paths['reverse'] if rev else native['scores'])[k]
            if not rev:assert entry[1]==flat[length*k:length*(k+1)]
            computed[k]=math.fsum(entry[1])/length
        outcome=src.ranking([computed[j] for j in range(n)])
        assert outcome==src.ranking(paths['reverse'] if rev else native['scores'])
    assert [basis[1,j][0] for j in range(n)]==paths['single']
    assert src.ranking([math.fsum(basis[1,j][1])/length for j in range(n)])==src.ranking(paths['single'])
    changed=[k for k in range(n) if native['scores'][k]!=paths['reverse'][k]]
    shifted=[k for k in range(n) if min(4,n-4*(k//4))!=min(4,n-4*((n-k-1)//4))]
    assert changed==shifted
    pairs=[]
    for a,b in ((10,11),(16,17)) if i==0 else ():
        l,r=native['rank'][a],native['rank'][b]
        pairs.append(dict(ranks=[a+1,b+1],pages=[l+1,r+1],
                          margins=[v[l]-v[r] for v in (native['scores'],paths['other'],paths['single'],paths['reverse'])]))
    return dict(panel=probe['panel'],pages=n,copies=10*n,neighbor_rows=20*n,
                whole_rows=2*n,scored_tokens=(counted+2*n)*length,
                archive_tokens=n*length,changed=[p+1 for p in changed],
                top=[p+1 for p in native['rank'][:5]],inversions=pairs)


def admit(root):
    if not __debug__:raise RuntimeError('enable assertions')
    _,dev=src.generate(root,'lfsm3')
    assert dev['prediction']['budgeted']<=5760 and dev['prediction']['one_time']<=1080
    assert len(dev['checks'])==2
    # Only the recorded pattern of changes is eligible for the amended branch.
    miss=[r['comparisons'][k]['moved'] for r in dev['checks'] for k in ('other','single','reverse')]
    if not any(miss):
        assert src.gate(dev)
        return dict(original=True,amended=False)
    assert miss==[[],*MOVED,[],[],[]]
    assert all(r['comparisons']['other']['top']==r['top'] for r in dev['checks'])
    try:src.gate(dev)
    except AssertionError:pass
    else:raise ValueError('the original development rule must still fail')
    f=root/'lfshape3/lfshape3.json'
    result=src.read(f)
    assert result['program']==MODULES['programs/document_shape.py']
    assert result['parent']==src.digest(root/'lfsm3/spec.json')
    reports=[]
    for i,row in zip(range(2),result['rows'],strict=True):
        prior=root/'lfsm3'/f'{i:04d}.json'
        assert row['source']==src.digest(prior)
        reports.append(panel(src.read(prior),row,i))
    assert sum(p['archive_tokens'] for p in reports)==816
    return dict(original=False,amended=True,panels=reports)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    print(json.dumps(admit(p.parse_args().work),allow_nan=False))
