"""Audit two disjoint adjacent swaps on a fixed reader. All comparisons are finite."""
from pathlib import Path
import argparse
import gzip
import json
import math

DATA=Path(__file__).resolve().parents[1]/'data'/'neighbor.json.gz'
POLS=('00','01','10','11')
BACKENDS=('split','plain')
SHAPES=('single','joint','reverse')
CUTS=(144,252)
# Each entry is [anonymous trace equivalence class, canonical grade, literal
# grade, capped, first logit margin, minimum margin before and including stop, length].
def validate(entry):
    a,b,c,d,u,v,n=entry
    assert type(a)==int and a>=0 and {b,c,d}<={0,1}
    assert 0<=v<=u and math.isfinite(u) and 1<=n<=24
    assert d==0 or n==24


def geometry(perms,side):
    assert set(perms)==set(POLS)
    sides=[side,side] if type(side)==int else side
    assert len(sides)==2 and all(type(s)==int and s in (0,1) for s in sides)
    assert all(len(v)==2 and all(sorted(s)==list(range(384)) for s in v) for v in perms.values())
    for name in POLS:
        z=[s[:] for s in perms['00']]
        for bit,k,side in zip(name,CUTS,sides,strict=True):
            if bit=='1':
                p=k if side==1 else 288-k
                z[side][p-1:p+1]=z[side][p-1:p+1][::-1]
        assert z==perms[name]
    seen=[]
    for k in range(289):
        def chosen(name):
            a,b=perms[name]
            return frozenset(a[:288-k]+[384+t for t in b[:k]])
        sets={name:chosen(name) for name in POLS}
        assert all(len(s)==288 for s in sets.values())
        if k in CUTS:
            assert len(set(sets.values()))==2
            assert len(sets['00']^sets['11'])==2
            j=CUTS.index(k)
            for key in POLS:
                assert sets[key]==sets[key[j]*2]
            seen.append(k)
        else:
            assert len(set(sets.values()))==1
    return seen


def same(vectors):
    return all(tuple(t[0] for t in v)==tuple(t[0] for t in vectors[0]) for v in vectors)


def examine(replay):
    assert set(replay)==set(POLS)
    out={}
    for name in POLS:
        a=replay[name]
        assert set(a['trials'])==set(SHAPES)
        assert set(a['curves'])==set(BACKENDS)==set(a['dense'])
        for b in BACKENDS:
            assert len(a['curves'][b])==289
            for t in a['curves'][b]+[a['dense'][b]]:
                validate(t)
        split=[]
        plain=[]
        for k in SHAPES:
            obs=a['trials'][k]
            assert len(obs['split'])==4 and len(obs['plain'])==2
            for t in obs['split']+obs['plain']:
                validate(t)
            split.append(obs['split'])
            plain.append(obs['plain'])
        u,v=[a['curves']['split'][k] for k in CUTS]
        z,w=[a['curves']['plain'][k] for k in CUTS]
        # Rows at each split are ordinary then crossed, hence B,M,O,C.
        cross=split[0]
        anchors=same([plain[0],[u,v],[z,w],[cross[0],cross[2]]])
        flat=sum(split+plain,[])+[u,v,z,w]
        out[name]=dict(grade=[t[1] for t in cross],literal=[t[2] for t in cross],
                       trace=[t[0] for t in cross], crossed=[cross[1][1],cross[3][1]],
                       singleton_gaps=[t[4] for t in cross],
                       min_gap=min(t[5] for t in flat),capped=sum(t[3] for t in flat),
                       anchors_match=anchors,repeatable=same(split) and same(plain))
    flags={}
    for b in BACKENDS:
        curves=[replay[p]['curves'][b] for p in POLS]
        flags[b]=dict(all_equal=same(curves),dense_equal=same([[replay[p]['dense'][b]] for p in POLS]),
                       count_different=sum(len({t[0] for t in row})!=1 for row in zip(*curves,strict=True)),
                       any_tie=sum(x[5]==0 for x in curves[0]),caps=sum(x[3] for x in curves[0]),
                       successes=sum(x[1] for x in curves[0]),
                       transitions=sum(x[0]!=y[0] for x,y in zip(curves[0],curves[0][1:])))
    for p in POLS:
        out[p]['backend_drift']=sum(x[0]!=y[0] for x,y in zip(*[replay[p]['curves'][b] for b in BACKENDS],strict=True))
    four=all(out[p]['crossed']==[1-int(p[0]),int(p[1])] for p in POLS)
    strong=(four and all(v['all_equal'] and v['dense_equal'] for v in flags.values()) and
            all(v['min_gap']>0 and not v['capped'] and v['repeatable'] and v['anchors_match'] and
                v['literal']==v['grade'] for v in out.values()))
    return dict(policies=out,curve=flags,four_patterns=four,robust=strong)


def report(data):
    assert data['target']==1 and data['outcome_informed'] is True and len(data['orders'])==2
    anchors=geometry(data['ranks'],data['side'])
    assert anchors==[144,252]
    result=[examine(q['replay']) for q in data['orders']]
    return dict(changed_counts=anchors,orders=result,robust_both=all(r['robust'] for r in result))


def load(path=DATA):
    return json.loads(gzip.decompress(path.read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DATA)
    print(json.dumps(report(load(p.parse_args().data)),indent=2,allow_nan=False))
