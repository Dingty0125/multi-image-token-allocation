"""Post hoc intersection of within-execution and across-execution receipt checks."""
import argparse,json,gzip
from . import recovery as r


def same(labels,i,j):
    return all(t[i]==t[j] for t in labels)


def summary(m):
    older=r.rates.read(r.rates.DATA/('rktrain'+m+'.json.gz'))
    repeat=r.strength.read(r.strength.DATA/('skytrain'+m+'.json.gz'))
    ids=r.layouts.aligned(older,repeat)
    trace=r.switches.read('rktrain'+m)
    bank=json.loads(gzip.decompress((r.switches.PATH/('joint'+m+'.json.gz')).read_bytes()))
    assert bank['reader']==m and bank['order']==['f1','n1','n4']
    assert len(bank['classes'])==1488
    parent=r.make(m)
    out={}
    for grade in ('score','exact'):
        for i,lo in enumerate(('f1','n1')):
            key='fixed' if i==0 else 'native'
            masks={k:set() for k in ('both','clear','clear_same','clear_identical')}
            rows={'double':[], 'forward':[], 'backward':[]}
            for j,(a,y) in enumerate(zip(older['examples'],repeat['examples'],strict=True)):
                labels=bank['classes'][j]
                assert len(labels)==2
                for seq in labels:
                    assert len(seq)==6
                    seen={}
                    for v in seq:assert type(v) is int and seen.setdefault(v,len(seen))==v
                t=trace['vectors'][j]['traces']
                assert same(labels,i,2)==(t[trace['levels'].index(lo)]==t[trace['levels'].index('n4')])
                names=[k+'.'+('B' if q=='B' else q+'14.'+str(a['slot'])) for k in (lo,'n4') for q in 'BMCO']
                series=[]
                flagged=False
                for w,(v,flag) in enumerate([(a,'tie'),(y,'any_tie')]):
                    cols=[ids[n][w] for n in names]
                    series.append(''.join(str(v[grade][s]) for s in cols))
                    flagged|=any(v[flag][s] or v['cap'][s] for s in cols)
                if not all(u[0::4]=='00' and u[3::4]=='11' for u in series):continue
                masks['both'].add(j)
                rows['double'].append(j)
                if series==['00110101']*2:rows['forward'].append(j)
                if series==['01010011']*2:rows['backward'].append(j)
                if flagged:continue
                masks['clear'].add(j)
                if same(labels,i,2) and same(labels,i+3,5):
                    masks['clear_same'].add(j)
                    if same(labels,2,5):masks['clear_identical'].add(j)
            def count(x):return dict(n=len(x),pairs=len({a//8 for a in x}))
            group={k:{name:count(v.intersection(subjects)) for name,subjects in rows.items()} for k,v in masks.items()}
            about=parent[grade][key]['overlap']
            for k in ('forward','backward'):
                for mask,suffix in [('both',''),('clear','.clear')]:
                    ref=about['g.'+k+suffix]
                    assert group[mask][k]==dict(n=ref['both'],pairs=ref['pairs'])
            out[grade+'.'+key]=group
    return out


def report():
    assert __debug__
    return {m:summary(m) for m in '37'}


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(report(),allow_nan=False))
