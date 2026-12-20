"""What happens to document grades if one final full stop is ignored?"""
import argparse
import gzip
import json
from pathlib import Path
from statistics import fmean

from . import grids

DATA=grids.DATA.parent/'period'
DOC=('mppeval3','mppeval7','mppevals')
MEASURES=('terminal','exact','no_period_exact','anls','no_period_anls','cap')
CONTRASTS=('O-B','M-C','O-M')


def check(obj,ref):
    assert obj['name']==ref['name'] and obj['name'] in DOC
    assert obj['groups']==ref['groups']==173 and len(obj['examples'])==834
    for row,r in zip(obj['examples'],ref['examples'],strict=True):
        assert all(r[k]==row[k] for k in ('group','display','iteration','slot'))
        cells=row['cells']
        assert len(cells)==16 and row['references']>0 and 0<=row['terminal']<=row['references']
        for j,(t,e,u,a,b,c) in enumerate(cells):
            assert {t,e,u,c}<={0,1} and 0<=a<=1 and 0<=b<=1 and a>=e and b>=u
            if not t and not row['terminal']:
                assert e==u and a==b
            if j<13:
                assert e==r['exact'][j] and a==r['score'][j] and c==r['cap'][j]
        assert cells[13][3]==r['baseline'][0]
        assert cells[14][3]==r['plain'][3+r['slot']]
        assert cells[15][3]==r['baseline'][1] and cells[15][1]==r['equal_exact']


def load(name,root=DATA,grid=grids.DATA):
    data=json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))
    check(data,grids.load(grid/(name+'.json.gz')))
    return data


def orient(r):
    g=r['cells']
    d=r['slot']
    z=grids.table(g,d)
    z.update(E=g[9+d],Eopp=g[10-d],H=g[11+d],Hopp=g[12-d],full=g[13],hard=g[14],equal=g[15])
    return z


def counts(cells):
    arr=list(cells)
    gained=sum(u>e for _,e,u,*_ in arr)
    lost=sum(u<e for _,e,u,*_ in arr)
    assert gained-lost==sum(u-e for _,e,u,*_ in arr)
    return dict(terminal=sum(v[0] for v in arr),before=sum(v[1] for v in arr),
                after=sum(v[2] for v in arr),gained=gained,lost=lost,capped=sum(v[-1] for v in arr))


def summaries(data):
    rows=data['examples']
    groups=[[] for _ in range(data['groups'])]
    views=[orient(r) for r in rows]
    for i,r in enumerate(rows):
        groups[r['group']].append(i)
    def grouped(f):
        return [fmean(f(views[i]) for i in ids) for ids in groups]
    out,columns={},{}
    for a in views[0]:
        estimates={}
        for j,name in enumerate(MEASURES):
            x=grouped(lambda q:q[a][j])
            columns[a,name]=x
            estimates[name]=fmean(x)
        out[a]=dict(scores=estimates,records=counts(q[a] for q in views))
    effects={}
    for k in CONTRASTS:
        l,r=k.split('-')
        for h in MEASURES[:-1]:
            effects[k+'.'+h]=[u-v for u,v in zip(columns[l,h],columns[r,h],strict=True)]
        for h in ('exact','anls'):
            effects[k+'.'+h+'_change']=[v-u for u,v in zip(effects[k+'.'+h],
                                                effects[k+'.no_period_'+h],strict=True)]
    def keep(v):
        return not (v['M'][-1] or v['C'][-1])
    sensitivity={name:fmean(grouped(lambda v:(v['M'][i]-v['C'][i])*int(keep(v))))
                 for i,name in enumerate(MEASURES[1:5],1)}
    ref=dict(total=sum(r['references'] for r in rows),terminal=sum(r['terminal'] for r in rows),
             with_terminal=sum(r['terminal']>0 for r in rows),all_terminal=sum(r['terminal']==r['references'] for r in rows))
    return dict(references=ref,summary=out,both_zero_if_any_cap=sensitivity,
                either_capped=sum(not keep(v) for v in views)),effects


def report(goods):
    import numpy as np
    from .panels import intervals,resample
    def signature(obj):
        return [tuple(r[k] for k in ('group','display','iteration','slot','references','terminal')) for r in obj['examples']]
    assert set(goods)==set(DOC)
    assert all(signature(goods[k])==signature(goods[DOC[0]]) for k in DOC)
    cols,result={},{}
    for name in DOC:
        result[name],values=summaries(goods[name])
        cols.update({name+'.'+k:v for k,v in values.items()})
    assert len(cols)==63
    matrix=np.column_stack(list(cols.values()))
    seed=np.random.SeedSequence(261217).spawn(3)[2]
    bootstrap=resample(matrix,np.random.default_rng(seed))
    return dict(readers=result,**intervals(matrix.mean(0),bootstrap,list(cols)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--grid',type=Path,default=grids.DATA)
    p.add_argument('--json',action='store_true')
    a=p.parse_args()
    result=report({k:load(k,a.data,a.grid) for k in DOC})
    if a.json:
        print(json.dumps(result,indent=2,allow_nan=False))
        return
    print('Retrospective sensitivity. One period removed from both predictions and references.')
    for key,r in result['readers'].items():
        print(key,'terminal counts and component means x 100')
        print('Arm        final    exact  revised     ANLS  revised')
        for k,z in r['summary'].items():
            print(f"{k:<10} {z['records']['terminal']:5}",*(f"{100*z['scores'][j]:8.3f}" for j in MEASURES[1:5]))
        for effect in CONTRASTS:
            for t in MEASURES[1:5]:
                d=result['scores'][key+'.'+effect+'.'+t]
                print(f"{effect:>5} {t:>18} {d['est']*100:8.3f}",end=' ')
                print(f"[{100*d['sim_lo']:.3f}, {100*d['sim_hi']:.3f}]" if 'sim_lo' in d else 'constant')
if __name__=='__main__':
    main()
