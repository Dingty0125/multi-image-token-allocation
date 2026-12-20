"""A paired change of spatial priority, followed by a change of reader at the same K and T."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from . import rates,receipt_rates
from .inference import holm
from .panels import resample,intervals
from .strength import flip

DATA=Path(__file__).resolve().parents[1]/'data'/'geometric'
PANELS={'train':('cord',186,'rktrain3'),'ceval':('cord',36,'kceval3'),'heval':('photo',136,'kheval3')}
PREFIX=('saliency3','spatial3','spatialS','priority','reader')
RATES=('f1','n1','n4')
ARMS=('B','M0','M1','C0','C1','O0','O1')
COLUMNS=[r+'.'+a for r in RATES for a in ARMS]+['full','one0','one1']
FIELDS=('score','exact','other','literal_other','cap','first','tie','invalid')
DIFF=('f1','n4','n4-f1','n1','n4-n1')
FAMILY=[name+'.'+term for name in PREFIX for term in DIFF]
SEED=261232


def validate(src):
    key=src['name']
    assert key.startswith('zx') and key[-1] in ('s','3')
    data,n,_=PANELS[key[2:-1]]
    assert src['groups']==n and src['dataset']==data and src['columns']==COLUMNS
    assert src['model']==('smol2' if key.endswith('s') else '3b')
    rows=src['examples']
    assert len(rows)==8*n
    same=set()
    for i,r in enumerate(rows):
        g,within=divmod(i,8)
        f,j=divmod(within,4)
        assert r['group']==g and r['display']==f and r['prompt']==j
        assert r['slot'] in (0,1) and r['annotated']==f^(j//2)^(j%2)
        for field in FIELDS:
            vals=r[field]
            assert len(vals)==len(COLUMNS) and set(vals)<={0,1}
        assert all(u<=v for u,v in zip(r['first'],r['tie']))
        assert all(not (v and (x or y)) for v,x,y in zip(r['invalid'],r['score'],r['other']))
        for field,other,label in [('score','other','same'),('exact','literal_other','literal_same')]:
            assert type(r[label])==bool and r[label]==rows[g*8][label]
            if r[label]:assert r[field]==r[other]
            else:assert all(x+y<=1 for x,y in zip(r[field],r[other]))
        if r['same']:same.add(g)
    if key[2:-1]=='train':assert len(same)==2
    return src


def read(path):
    value=validate(json.loads(gzip.decompress(path.read_bytes())))
    assert path.name==value['name']+'.json.gz'
    return value


def align(base,q,s):
    panel=q['name'][2:-1]
    assert q['name']=='zx'+panel+'3' and s['name']=='zx'+panel+'s'
    assert base['name']==PANELS[panel][2] and q['groups']==s['groups']==base['groups']
    for b,u,v in zip(base['examples'],q['examples'],s['examples'],strict=True):
        for name in ('group','display','prompt','slot','annotated','same','literal_same'):
            assert u[name]==v[name]
            if name in b:assert b[name]==u[name]
        if 'same_total' in b:assert b['same_total']==u['same']


def indices(d):
    assert d in (0,1)
    ty=str(d)
    return {k:COLUMNS.index(k+(ty if k.endswith(('O','M','C','one')) else ''))
            for k in [r+'.'+a for r in RATES for a in 'BMCO']+['full','one']}


SELECT=(indices(0),indices(1))


def tabulate(src,direction):
    rows=src['examples']
    n=len(rows)
    assert direction in ('slot','annotated')
    out={}
    for name in SELECT[0]:
        item={}
        for field in FIELDS:
            label={'other':'same','literal_other':'literal_same'}.get(field)
            item[field]=sum(v[field][SELECT[v[direction]][name]] for v in rows if label is None or not v[label])
        out[name]=item
    return dict(answers=n,unequal=sum(not v['same'] for v in rows),
                literal_unequal=sum(not v['literal_same'] for v in rows),cells=out)


def contrasts(src,field,direction='slot'):
    assert field in ('score','exact') and direction in ('slot','annotated')
    rows=[]
    for row in src['examples']:
        x=row[field]
        m=SELECT[row[direction]]
        a,b,c=(x[m[t+'.M']]-x[m[t+'.C']] for t in ('f1','n4','n1'))
        rows.append([a,b,b-a,c,b-c])
    return np.asarray(rows).reshape(src['groups'],8,5).mean(1)


def joint(data):
    assert len(data)==3
    a,b,c=data
    assert a.shape==b.shape==c.shape and a.ndim==2 and a.shape[1]==5
    return np.column_stack((a,b,c,b-a,c-b))


def decisions(out):
    tests={}
    for reader in PREFIX[:3]:
        status={}
        for name,low in (('fixed','f1'),('native','n1')):
            keys=[reader+'.'+t for t in (low,'n4','n4-'+low)]
            x,y,z=(out['scores'][k] for k in keys)
            ok=x.get('sim_hi',1)<0 and y.get('sim_lo',-1)>0 and z.get('sim_lo',-2)>0
            status[name]=bool(ok)
        tests[reader]=status
    tests['both_priorities']=tests['saliency3']['fixed'] and tests['spatial3']['fixed']
    tests['both_spatial_readers']=tests['spatial3']['fixed'] and tests['spatialS']['fixed']
    return tests


def assess(matrix,permutations=True):
    assert matrix.shape[1]==25 and len(matrix)>=2 and np.isfinite(matrix).all()
    flat=np.ptp(matrix,axis=0)==0
    if flat.all():
        out=dict(critical=None,scores={k:dict(est=float(w),se=0.) for k,w in zip(FAMILY,matrix[0])},
                 draws=0,simultaneous=list(FAMILY))
    else:
        out=intervals(matrix.mean(0),resample(matrix,np.random.default_rng(SEED)),FAMILY)
    out['seed']=SEED
    out['descriptive']=[k for k,b in zip(FAMILY,flat) if b]
    if permutations:
        checks=flip(matrix,FAMILY,SEED+1)
        test={k:(1. if flat[j] else v) for j,(k,v) in enumerate(checks['p'].items())}
        adjusted=holm(test)
        checks['holm']={k:adjusted[k] for k in FAMILY}
        for k in out['descriptive']:
            checks['holm'][k]=checks['p'][k]=None
        out['sign_flip']=checks
    for j,key in enumerate(FAMILY):
        row=out['scores'][key]
        count=int(round(matrix[:,j].sum()*8))
        assert abs(row['est']-count/(8*len(matrix)))<1.e-12
        row['net_count']=count
        assert flat[j]==('sim_hi' not in row)
    out['reversal']=decisions(out)
    return out


def baseline(panel,root=None):
    name=PANELS[panel][2]
    module=receipt_rates if panel=='train' else rates
    folder=module.DATA if root is None else root/module.DATA.name
    return module.read(folder/(name+'.json.gz'))


def summary(src):
    rows=src['examples']
    return dict(route_hits=sum(r['slot']==r['annotated'] for r in rows),questions=len(rows),
                flags={k:sum(sum(r[k]) for r in rows) for k in ('first','tie','cap','invalid')},
                selected=tabulate(src,'slot'),annotated=tabulate(src,'annotated'))


def compare(panel,root=None,permutations=True):
    base=baseline(panel,root)
    folder=DATA if root is None else root/DATA.name
    q,s=[read(folder/('zx'+panel+m+'.json.gz')) for m in '3s']
    align(base,q,s)
    out=dict(panel=panel,groups=base['groups'],readers={z['name']:summary(z) for z in (q,s)})
    for field in ('score','exact'):
        v=[receipt_rates.contrasts(base,field),contrasts(q,field),contrasts(s,field)]
        out[field]=assess(joint(v),permutations)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panels',nargs='+',choices=PANELS)
    p.add_argument('--graded',type=Path)
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    for panel in args.panels:
        out=compare(panel,args.graded)
        if args.json:
            print(json.dumps(out,indent=2))
            continue
        print(panel,out['groups'],out['score']['reversal'])
        for k,v in out['score']['scores'].items():
            print(k,*(None if t not in v else round(100*v[t],3) for t in ['est','sim_lo','sim_hi']))

if __name__=='__main__':
    main()
