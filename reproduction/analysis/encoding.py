"""Simultaneous paired comparisons with the same mask and detector in two encoding layouts."""
from pathlib import Path
import argparse,gzip,json
import numpy as np
from . import geometric as geo
from . import receipt_rates as receipts
from .inference import holm
from .panels import resample,intervals
from .strength import flip

DATA=Path(__file__).resolve().parents[1]/'data'/'encoding'
SETTINGS=('saliency3','spatial3','saliency7')
LAYOUTS=('separate','joint')
DIRECTIONS=LAYOUTS+('difference',)
FAMILY=[r+'.'+t+'.'+d for r in SETTINGS for t in DIRECTIONS for d in geo.DIFF]
SEED=261245
NAMES=('eztrain3','eztrain7')
FLAGS=('score','exact','other','literal_other','invalid','cap','first')
DRIFT=('text','value','grade','exact','length','first_token','sequence')
assert len(set(FAMILY))==len(FAMILY)==45


def validate(z):
    key=z['name']
    assert key in NAMES and z['groups']==186 and z['columns']==geo.COLUMNS
    assert z['modes']==(['saliency','spatial'] if key=='eztrain3' else ['saliency'])
    assert len(z['examples'])==1488 and len(z['features'])==372
    assert 0<=z['order_drift']<=186
    for i,v in enumerate(z['features']):
        assert (v['group'],v['display'])==divmod(i,2)
        assert -1.01<v['site_min']<=1.01 and -.01<v['cos']<=1.01 and 0<=v['n_under']<=768
    for i,row in enumerate(z['examples']):
        g,t=divmod(i,8)
        f,j=divmod(t,4)
        assert (row['group'],row['display'],row['prompt'])==(g,f,j)
        assert row['slot'] in (0,1) and row['annotated']==f^(j//2)^(j%2)
        assert set(row['results'])==set(z['modes'])
        for mode,a in row['results'].items():
            assert set(a)=={'joint','separate','changes'}
            for t in LAYOUTS:
                assert set(a[t])==set(FLAGS)
                for col in FLAGS:
                    vec=a[t][col]
                    assert len(vec)==24 and set(vec)<={0,1}
                    assert vec[21:]==row['results']['saliency'][t][col][21:]
                assert all(not (p and (x or y)) for p,x,y in zip(a[t]['invalid'],a[t]['score'],a[t]['other']))
            ch=a['changes']
            assert set(ch)==set(DRIFT)
            for col in DRIFT:
                n=21 if (mode=='saliency' and col in ('first_token','sequence')) else 0
                assert len(ch[col])==24 and ch[col][:n]==[None]*n and set(ch[col][n:])<={0,1}
                assert ch[col][21:]==row['results']['saliency']['changes'][col][21:]
            for field,flag in [('score','grade'),('exact','exact')]:
                assert ch[flag]==[int(u!=v) for u,v in zip(a['joint'][field],a['separate'][field])]
            assert all(x<=y<=t and z0<=t for x,y,z0,t in zip(ch['grade'],ch['value'],ch['exact'],ch['text']))
            assert all(s is None or max(x,y,f)<=s for x,y,f,s in
                       zip(ch['text'],ch['length'],ch['first_token'],ch['sequence']))
    return z


def read(path):
    z=validate(json.loads(gzip.decompress(path.read_bytes())))
    assert path.name==z['name']+'.json.gz'
    return z


def reconcile(z,graded=None):
    reader=z['name'][-1]
    def get(package,folder,key):
        directory=package.DATA if graded is None else graded/folder
        data=package.read(directory/(key+'.json.gz'))
        for old,new in zip(data['examples'],z['examples'],strict=True):
            for k in ('group','slot','annotated','display','prompt'):assert new[k]==old[k]
            yield old,new
    for a,b in get(receipts,'receipts','rktrain'+reader):
        sel=b['results']['saliency']['separate']
        for x,y in [('score','score'),('exact','exact'),('fail','invalid')]:
            assert a[x][28:35]+a[x][:7]+a[x][21:28]==sel[y][:21]
    if reader=='3':
        for a,b in get(geo,'geometric','zxtrain3'):
            sel=b['results']['spatial']['separate']
            for x in FLAGS:assert a[x]==sel[x]


def series(z,mode,typ):
    rows=[{k:r[k] for k in ('group','display','prompt','slot','annotated')}|r['results'][mode][typ]
          for r in z['examples']]
    return dict(groups=z['groups'],examples=rows)


def drift(z):
    def report(mode,indices):
        obs=[r['results'][mode] for r in z['examples']]
        result={}
        for field in DRIFT:
            vals=[r['changes'][field][j] for r in obs for j in indices if r['changes'][field][j] is not None]
            result[field]={'changed':sum(vals),'known':len(vals)}
        for typ in LAYOUTS:
            result[typ]={col:sum(r[typ][col][j] for r in obs for j in indices) for col in FLAGS}
        result['total']=len(obs)*len(indices)
        return result
    vis=z['features']
    return dict(order_drift=z['order_drift'],
                below=sum(v['cos']<=.999 for v in vis),displays=len(vis),
                cos_min=min(v['cos'] for v in vis),cos_mean=float(np.mean([v['cos'] for v in vis])),
                site_min=min(v['site_min'] for v in vis),site_under=sum(v['n_under'] for v in vis),
                full=report('saliency',[21]),single_source=report('saliency',[22,23]),
                interventions={r:report(r,range(21)) for r in z['modes']})


def matrix(data,field):
    assert len(data)==2 and [x['name'] for x in data]==list(NAMES)
    for a,b in zip(data[0]['examples'],data[1]['examples'],strict=True):
        assert all(a[k]==b[k] for k in ('group','display','prompt','slot','annotated'))
    arrays=[]
    for name in SETTINGS:
        z=data[int(name.endswith('7'))]
        a,b=[geo.contrasts(series(z,name[:-1],t),field) for t in LAYOUTS]
        arrays.extend([a,b,b-a])
    return np.column_stack(arrays)


def decisions(scores):
    out={}
    for arm in SETTINGS:
        obj={}
        for tag,low in [('fixed','f1'),('native','n1')]:
            selected={}
            for method in LAYOUTS:
                x,y,z=[scores['.'.join([arm,method,k])] for k in (low,'n4','n4-'+low)]
                selected[method]=(x.get('sim_hi',1)<0 and y.get('sim_lo',-1)>0 and z.get('sim_lo',-1)>0)
            obj[tag]=dict(**selected,both=all(selected.values()))
        out[arm]=obj
    return out

def assess(mat,permutations=True):
    assert mat.ndim==2 and mat.shape[1]==45 and len(mat)>1
    assert np.isfinite(mat).all() and np.array_equal(np.rint(mat*8),mat*8)
    flat=np.ptp(mat,axis=0)==0
    out=intervals(mat.mean(0),resample(mat,np.random.default_rng(SEED)),FAMILY)
    out['seed']=SEED
    out['descriptive']=[k for k,b in zip(FAMILY,flat,strict=True) if b]
    if permutations:
        x=flip(mat,FAMILY,SEED+1)
        ps={k:1. if flat[i] else x['p'][k] for i,k in enumerate(FAMILY)}
        x['holm']=holm(ps)
        for k in out['descriptive']:x['p'][k]=x['holm'][k]=None
        out['sign_flip']=x
    for i,k in enumerate(FAMILY):
        r=out['scores'][k]
        count=int(round(mat[:,i].sum()*8))
        assert abs(r['est']-count/(8*len(mat)))<1.e-12
        r['net_count']=count
        assert flat[i]==('sim_hi' not in r)
    out['reversal']=decisions(out['scores'])
    return out


def evaluate(root=None):
    path=DATA if root is None else root/'encoding'
    records=[read(path/(k+'.json.gz')) for k in NAMES]
    for z in records:reconcile(z,root)
    return {field:assess(matrix(records,field)) for field in ('score','exact')}|{'diagnostics':{z['name']:drift(z) for z in records}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graded',type=Path)
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    out=evaluate(args.graded)
    if args.json:
        print(json.dumps(out,sort_keys=True,allow_nan=False,indent=2))
        return
    for field in ('score','exact'):
        a=out[field]
        print(field,'simultaneous 95%, percentage points')
        for k,y in a['scores'].items():
            print(k,*(round(y[t]*100,2) if t in y else '-' for t in ('est','sim_lo','sim_hi')))
        print(a['reversal'])
    for key,a in out['diagnostics'].items():
        print(key,'displays',a['displays'],'below visual threshold',a['below'],'full grade drift',a['full']['grade'])
        for tag,v in a['interventions'].items():
            print(key,tag,'split grade drift',v['grade'])


if __name__=='__main__':main()

