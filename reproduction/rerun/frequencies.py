"""Aggregate selection frequencies. No predicted text, per-document mask or source identifier leaves grading."""
from pathlib import Path
import argparse,json,os
from .score import read,item,plan,checked,inventory,store_grade
from .receipt_rates import generate
from .mixed import spatial
from analysis import receipt_rates

SIZES=(12,48,84,96,192,336)
KEYS=('rktrain3','rktrain7')


def collect(work,archived=None):
    pairs,_,_=inventory(work,'cord','train')
    geom=spatial()
    assert len(pairs)==186 and sorted(geom)==list(range(384))
    results={}
    for key in KEYS:
        src=generate(work,key)
        root=receipt_rates.DATA if archived is None else archived/'receipts'
        assert src==receipt_rates.read(root/(key+'.json.gz'))
        rows={k:dict(hits=[0]*384,common=0,hist=[0]*(k+1)) for k in SIZES}
        for i,(uid,block) in enumerate(pairs):
            data=read(item(work,key,i))
            assert uid==data['key']
            for j,weights in enumerate(data['weights']):
                order=sorted(range(384),key=lambda t:(-weights[t],t))
                for k,row in rows.items():
                    actual=set(order[:k])
                    assert len(actual)==k
                    for f,view in enumerate(data['galleries']):
                        slot=j^f
                        masks=[{x%384 for x in ids if x//384==slot}
                               for r in view['levels'] for ids in r['ids']]
                        assert actual in masks
                        assert all(m==actual for m in masks if len(m)==k)
                    for t in actual:row['hits'][t]+=1
                    match=len(actual.intersection(geom[:k]))
                    row['common']+=match
                    row['hist'][match]+=1
        for k,row in rows.items():
            assert sum(row['hits'])==372*k and 0<=min(row['hits'])<=max(row['hits'])<=372
            assert row['common']==sum(row['hits'][i] for i in geom[:k])
            assert sum(row['hist'])==372
            assert row['common']==sum(i*h for i,h in enumerate(row['hist']))
        results[key]={str(n):v for n,v in rows.items()}
    return dict(documents=372,grid=[24,16],geometry=geom,summary=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--data',type=Path)
    a=p.parse_args()
    os.umask(0o077)
    obj=collect(a.work,a.data)
    path=a.work/'graded'/'support.json.gz'
    store_grade(obj,path)
    print(path)
