"""Distinguish matches to a competing answer from responses matching neither reference."""
from collections import Counter
from itertools import product
from pathlib import Path
from hashlib import sha256
import argparse
import gzip
import json
import numpy as np
from .rates import RATES
from .panels import resample,intervals

DATA=Path(__file__).resolve().parents[1]/'data'/'competitors'
SEED=261225
CATEGORIES='TRU'
EFFECTS=('D','r','u','r-u')
LEVELS=('f1','n4','n4-f1','n1','n4-n1')
KEYS=tuple(z+m for z in ('kheval','kceval','rktrain') for m in '37')
# Each picked M value contributes its own column. C contributes its negative.
VECTOR=np.array([[1,0,0,0],[0,-1,0,-1],[0,0,-1,1]],dtype=int)
MIN=VECTOR.min(0)
MAX=VECTOR.max(0)


def read(f):
    z=json.loads(gzip.decompress(f.read_bytes()))
    key=z['name']
    assert key in KEYS and f.name==key+'.json.gz' and z['schedule']==list(RATES)
    expected=184 if key.startswith('rk') else (136 if key.startswith('kh') else 36)
    assert z['eligible']==expected and z['groups']==(186 if expected==184 else expected)
    assert z['dataset']==('photo' if expected==136 else 'cord')
    assert len(z['rows'])==8*expected
    ids=Counter()
    for i,row in enumerate(z['rows']):
        ids[row['group']]+=1
        assert 0<=row['group']<z['groups']
        assert row['position']==i%8 and row['pick'] in (0,1)
        assert row['source']==((i//4)^(i//2)^i)&1
        for k in ('score','exact'):
            assert len(row[k])==14 and set(row[k])<=set(CATEGORIES)
            assert len(z['full'][k])==5
        for k in ('tie','cap','fail'):
            assert len(row[k])==14 and set(row[k])<={0,1}
        for a,t in zip(row['fail'],row['score'],strict=True):
            if a:assert t=='U' and z['dataset']=='cord'
    assert len(ids)==expected and set(ids.values())=={8}
    assert list(ids.elements())==sorted(row['group'] for row in z['rows'])==[row['group'] for row in z['rows']]
    return z


def pieces(m,c,mp=False,cp=False):
    # Minimize and maximize each linear functional over a *single* category for each response.
    a,b=(VECTOR[CATEGORIES.index(t)] for t in (m,c))
    y=a-b
    lo=(MIN if mp else a)-(MAX if cp else b)
    hi=(MAX if mp else a)-(MIN if cp else b)
    assert y[0]==y[1]+y[2] and y[3]==y[1]-y[2]
    assert np.all(lo<=y) and np.all(y<=hi)
    return np.stack((lo,y,hi))


def contrasts(row,field):
    z={}
    for t in ('f1','n1','n4'):
        j=2*RATES.index(t)
        x=row[field][j:j+2]
        flags=[bool(row['tie'][v] or row['cap'][v]) for v in (j,j+1)]
        z[t]=pieces(*x,*flags)
    for t in ('f1','n1'):
        z['n4-'+t]=z['n4']-z[t][::-1]
    return np.hstack([z[k] for k in LEVELS])


def counts(rows,field):
    out={}
    for i,k in enumerate(RATES):
        j=2*i
        table=Counter(r[field][j:j+2] for r in rows)
        pair={a+b:table[a+b] for a,b in product(CATEGORIES,repeat=2)}
        cells={}
        for u,label in enumerate('MC',j):
            vals=Counter(r[field][u] for r in rows)
            d={name:vals[name] for name in CATEGORIES}
            d.update({name:sum(r[name][u] for r in rows) for name in ('tie','cap','fail')})
            assert d['T']+d['R']+d['U']==len(rows)
            if field=='score':d['U_excluding_invalid']=d['U']-d['fail']
            cells[label]=d
        a,b=[cells[x] for x in 'MC']
        assert a['T']-b['T']==b['R']-a['R']+b['U']-a['U']
        out[k]=dict(transition=pair,cells=cells)
    return out


def decision(x,tag):
    def pos(t):return x[t].get('sim_lo',0)>0.
    def neg(t):return x[t].get('sim_hi',0)<0.
    reversal=neg(tag+'.D') and pos('n4.D') and pos('n4-'+tag+'.D')
    low=pos(tag+'.r-u')
    high=pos('n4.r-u')
    return dict(reversal=reversal,majority_neither_low=neg(tag+'.D') and low,
                majority_competing_high=pos('n4.D') and high,
                prediction=reversal and low and high,
                increase_competing_term=pos('n4-'+tag+'.r'),
                increase_neither_term=pos('n4-'+tag+'.u'))


def panel(z,field):
    raw=np.stack([contrasts(y,field) for y in z['rows']])
    blocks=raw.reshape(z['eligible'],8,3,20).mean(axis=1)
    names=[t+'.'+e for t in LEVELS for e in EFFECTS]
    mat=blocks[:,1,:]
    assert np.allclose(mat[:,0::4],mat[:,1::4]+mat[:,2::4])
    assert np.allclose(mat[:,3::4],mat[:,1::4]-mat[:,2::4])
    paired=intervals(mat.mean(0),resample(mat,np.random.default_rng(SEED)),names)
    totals=raw.sum(0)
    for i,key in enumerate(names):
        x=paired['scores'][key]
        lo,y,hi=map(int,totals[:,i])
        assert lo<=y<=hi and abs(x['est']-y/len(raw))<1.e-11
        x.update(lower_count=lo,point_count=y,upper_count=hi)
    conditions={k:decision(paired['scores'],t) for k,t in (('fixed','f1'),('native','n1'))}
    return dict(joint=paired,counts=counts(z['rows'],field),verdict=conditions,all_pairs=z['full'][field])


def report(f):
    z=read(f)
    return dict(name=z['name'],input_sha256=sha256(f.read_bytes()).hexdigest(),seed=SEED,
           pairs=z['groups'],included=z['eligible'],requests=len(z['rows']),
           route_misses=sum(r['pick']!=r['source'] for r in z['rows']),
           primary=panel(z,'score'),literal=panel(z,'exact'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys',choices=KEYS,nargs='+')
    parser.add_argument('--data',type=Path,default=DATA)
    args=parser.parse_args()
    for k in args.keys:
        print(json.dumps(report(args.data/(k+'.json.gz')),indent=2,allow_nan=False))
