"""Ordinary executions at matched masks, direct baselines, and the cost of previewing."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import fmean

from . import grids

DATA=grids.DATA.parent/'ordinary'
PANELS=(('mheval3','mheval7'),('mceval3','mceval7'),('mppeval3','mppeval7','mppevals'))
DIRECT=('full','equal','hard','attention','cosine','checker','diverse','global_rank')
BASE=('B','M','C','O','Opp','plainB','plainO','plainOpp')
ANCHORS=('B','O','Opp')


def charge(key):
    """Reported per-request visual appearances. The encoder and scoring work are extra."""
    doc = key.startswith('mpp')
    k, p, total = (384,384,810 if key.endswith('s') else 1536) if doc else (288,96,768)
    preview = '3b' if doc else key[-1]+'b'
    return dict(reader=k,preview=p,total=total,preview_reader=preview,
                equal=k+p,preview_plus_reader=k+p,external=doc and not key.endswith('3'))


def check(data,original):
    assert data['name']==original['name'] and data['groups']==original['groups']
    name=data['name']
    assert name in sum(PANELS,())
    doc=name.startswith('mpp')
    controls = DIRECT[:3 if name.endswith('s') else 5 if doc else 8]
    columns = set(BASE+controls)
    columns.update(['E'] if doc else ['quota'+str(i) for i in range(9)])
    for row,r in zip(data['examples'],original['examples'],strict=True):
        assert all(row[k]==r[k] for k in ('group','display','iteration','annotated','slot'))
        s=row['scores']
        assert set(s)==columns
        assert len(row['string_drift'])==3 and set(row['string_drift'])<={0,1}
        for g,e,c in s.values():
            assert 0<=g<=1 and e in (0,1) and c in (0,1)
        for j,anchor in enumerate(ANCHORS):
            if not row['string_drift'][j]:
                assert s[anchor][:2]==s['plain'+anchor][:2]
        for m,metric in enumerate(('score','exact','cap')):
            grid=grids.table(r[metric],r['slot'])
            assert all(s[k][m]==grid[k] for k in ('B','M','C','O'))
            assert s['Opp'][m]==grid['Oopp']
            if doc:
                assert s['E'][m]==r[metric][9+r['slot']]
        aliases={'dense':'full','native':'attention','saliency':'global_rank','grid':'checker',
                 'diversity':'diverse','anchor':'cosine','balanced':'equal','equal':'equal','hard':'hard'}
        for k,v in zip(original['columns'],r['baseline'],strict=True):
            if k!='single':
                assert v==s[aliases[k]][0]
        if doc:
            d=r['slot']
            assert s['equal'][1]==r['equal_exact']
            for k,j in [('plainB',1),('plainO',2-2*d),('plainOpp',2*d),('hard',3+d)]:
                assert s[k][0]==r['plain'][j]
        else:
            for k,j in [('plainB',4),('plainO',7),('plainOpp',1),('hard',8)]:
                assert s[k]==s['quota'+str(j)]


def load(name,root=DATA,grid=grids.DATA):
    obj=json.loads(gzip.decompress((root/(name+'.json.gz')).read_bytes()))
    check(obj,grids.load(grid/(name+'.json.gz')))
    return obj


def statistics(data,field):
    """Point differences are means of within-group differences."""
    docs=data['examples']
    groups=[[] for _ in range(data['groups'])]
    for row in docs:
        groups[row['group']].append(row)
    s=docs[0]['scores']
    columns={k:[fmean(x['scores'][k][field] for x in g) for g in groups] for k in s}
    changed={}
    for j,k in enumerate(ANCHORS):
        changed[k]=dict(strings=sum(x['string_drift'][j] for x in docs),
                        grades=sum(x['scores'][k][field]!=x['scores']['plain'+k][field] for x in docs))
    sum_string=sum(max(x['string_drift']) for x in docs)
    caps={k:sum(x['scores'][k][2] for x in docs) for k in s}
    effects={}
    def diff(a,b):
        assert a+'-'+b not in effects
        effects[a+'-'+b]=[u-v for u,v in zip(columns[a],columns[b],strict=True)]
    for i in ('M','O','plainO'):
        for j in DIRECT:
            if j in columns:
                diff(i,j)
    for k in ANCHORS:
        diff(k,'plain'+k)
    diff('M','plainB')
    diff('plainO','plainB')
    diff('hard','equal')
    effects['gain_drift']=[v-w for v,w in zip(effects['O-plainO'],effects['B-plainB'],strict=True)]
    for i,x in enumerate(effects['gain_drift']):
        assert math.isclose(x,columns['O'][i]-columns['B'][i]-effects['plainO-plainB'][i],
                            rel_tol=0,abs_tol=1e-12)
    desc=dict(n=len(docs),groups=len(groups),means={k:fmean(v) for k,v in columns.items()},
              string_drift_any=sum_string,by_anchor=changed,cap_count=caps,
              visual_appearances=charge(data['name']))
    return desc,effects


def compare(items,field=0):
    from .panels import aligned,intervals,resample
    import numpy as np
    seeds=np.random.SeedSequence(261217).spawn(len(PANELS))
    point,boot,names,descriptive=[],[],[],{}
    assert set(items)==set(sum(PANELS,()))
    for pairs,seed in zip(PANELS,seeds,strict=True):
        aligned([items[k] for k in pairs])
        corp={}
        for key in pairs:
            detail,columns=statistics(items[key],field)
            descriptive[key]=detail
            corp.update({key+'.'+k:v for k,v in columns.items()})
        matrix=np.column_stack(list(corp.values()))
        names.extend(corp)
        point.extend(matrix.mean(axis=0))
        boot.append(resample(matrix,np.random.default_rng(seed)))
    assert len(names)==4*(8*3+7)+2*(5*3+7)+(3*3+7)
    return dict(grading=('primary','exact')[field],summary=descriptive,
                **intervals(np.asarray(point),np.column_stack(boot),names))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--grid',type=Path,default=grids.DATA)
    parser.add_argument('--exact',action='store_true')
    parser.add_argument('--json',action='store_true')
    args=parser.parse_args()
    items={k:load(k,args.data,args.grid) for k in sum(PANELS,())}
    result=compare(items,int(args.exact))
    if args.json:
        print(json.dumps(result,allow_nan=False,indent=2))
        return
    print('Scores x 100. Plain executions and controlled comparisons. All retrieval errors retained.')
    cols=DIRECT+('plainB','plainO','B','M','C','O')
    print('Run'.ljust(12),*(k.rjust(11) for k in cols))
    for name,s in result['summary'].items():
        t=s['means']
        print(name.ljust(12),*(f'{t[k]*100:11.3f}' if k in t else '-'.rjust(11) for k in cols))
    print('Simultaneous intervals calibrated over',len(result['simultaneous']),'contrasts.')
    for k,s in result['scores'].items():
        if k.split('.')[1] in ('M-hard','O-hard','O-equal','plainO-equal','gain_drift'):
            band=f"[{100*s['sim_lo']:.3f}, {100*s['sim_hi']:.3f}]" if 'sim_lo' in s else 'constant sample'
            print(k.ljust(26),f"{100*s['est']:7.3f}",band)

if __name__=='__main__':
    main()
