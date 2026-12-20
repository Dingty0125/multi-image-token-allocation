"""Fixed-length GPU traces. Cluster repetitions by the original development pair or document."""
import argparse
import gzip
from itertools import combinations
import json
import math
from pathlib import Path
import numpy as np
from .panels import intervals,resample

DATA=Path(__file__).resolve().parents[1]/'data'/'service'
SOURCES={'h':('photo',16),'c':('cord',16),'q':('charts',24),'d':('mp',32)}
COLD=('dense','equal','probe','hard','B','M','O','E')
CONTROL=('B','M','O','E')
CUT=('Dense','Raw','O','C','S')
KEYS=tuple(k+'dev'+m for k in ('lh','lc','lq','ld','b2l') for m in '37')


def contrasts(row,multi):
    joint=[]
    for phase,names in [('cold',COLD)]+([] if multi else [('two',CONTROL),('two_saved',CONTROL)]):
        for v,w in combinations(names,2):
            for metric in (('ms',) if phase=='two_saved' else ('first','ms')):
                target=phase+'.'+w+'-'+v+'.'+metric
                row[target]=row[phase+'.'+w+'.'+metric]-row[phase+'.'+v+'.'+metric]
                joint.append(target)
    if not multi:
        joint+=[k for k in row if k.startswith(('rebuild_minus_saved.','twocall_delta.'))]
    return sorted(joint)


def validate(obj):
    key=obj['name']
    assert key in KEYS and obj['split']=='dev' and obj['repetitions']==2
    assert obj['model']==key[-1]+'b'
    unit,depth=(1024,36) if key[-1]=='3' else (2048,28)
    if key.startswith('b2'):
        assert obj['groups']==len(obj['examples'])==16
        for i,obs in enumerate(obj['examples']):
            assert obs['corpus']==('charts' if i<8 else 'mp')
            assert len(obs['reps'])==2 and obs['full']>2*obs['n']+18
            for rep in obs['reps']:
                assert set(rep)==set(CUT)
                for name,v in rep.items():
                    x=v['total']
                    assert 0<x['wall_ms']<math.inf and x['increment_bytes']==x['peak_bytes']-x['resident_bytes']>=0
                    assert 0<x['resident_bytes'] and x['prefill_ms']>0 and x['decode_ms']>0
                    assert x['decode_positions']==depth*3
                    assert x['wall_ms']+2>=x['prefill_ms']+x['decode_ms']
                    assert all(map(math.isfinite,x.values()))
                    stored=obs['full']*depth-(0 if name=='Dense' else (depth-2)*obs['n'])
                    assert x['kv_bytes']==unit*stored
                    assert x['prefill_positions']==stored+(2*obs['full'] if name=='S' else 0)
                    for k,vec in zip(('prefill_ms','decode_ms'),v['layers'],strict=True):
                        assert len(vec)==depth and all(t>=0 and math.isfinite(t) for t in vec)
                        assert abs(sum(vec)-x[k])<1.e-6
    else:
        src,n=SOURCES[key[1]]
        assert src==obj['dataset'] and n==obj['groups']==len(obj['examples'])
        cols=None
        for obs in obj['examples']:
            assert len(obs)==2
            for x in obs:
                if cols is None:cols=set(x)
                assert cols==set(x) and all(map(math.isfinite,x.values()))
                for name in COLD:
                    prefix='cold.'+name+'.'
                    assert 0<x[prefix+'first']<=x[prefix+'ms']
                    assert x[prefix+'extra']==x[prefix+'peak']-x[prefix+'base']>=0
                if src!='mp':
                    for name in CONTROL:
                        p='build.'+name+'.'
                        assert x[p+'states']==(2 if name in ('O','E') else 1)
                        assert 0<x[p+'kv']<=x[p+'payload']<=x[p+'storage']
                        assert x[p+'kv']==x[p+'encoded_prefix_positions']*depth*unit
                        want=sum(x[k] for k in ('prepare.ms',p+'ms','one.'+name+'.ms','two.'+name+'.ms'))
                        assert x['two_saved.'+name+'.ms']==want
                        assert x['twocall_delta.'+name+'.ms']==want-x['cold_plus_rebuild.'+name+'.ms']
    return obj


def read(path):
    obj=validate(json.loads(gzip.decompress(path.read_bytes())))
    assert path.name==obj['name']+'.json.gz'
    return obj


def cut_report(obj):
    summary={}
    layer={}
    for dataset in ('charts','mp'):
        rows=[v for obs in obj['examples'] if obs['corpus']==dataset for v in obs['reps']]
        for name in CUT:
            vals=[row[name] for row in rows]
            key=dataset+'.'+name
            layer[key]=dict(zip(('prefill_ms','decode_ms'),np.mean([v['layers'] for v in vals],axis=0).tolist()))
            for term in vals[0]['total']:
                x=np.array([v['total'][term] for v in vals])
                summary[key+'.'+term]=dict(est=float(x.mean()),med=float(np.median(x)),q1=float(np.quantile(x,.25)),
                                           q3=float(np.quantile(x,.75)),count=len(x))
    return dict(name=obj['name'],scores=summary,layer_means=layer,audit=obj['audit'])


def cold_report(obj):
    rows=[]
    multi=obj['dataset']=='mp'
    for first,second in obj['examples']:
        row={k:(v+second[k])/2 for k,v in first.items()}
        joint=contrasts(row,multi)
        assert len(set(joint))==len(joint)==(56 if multi else 86)
        rows.append(row)
    cols=sorted(rows[0])
    matrix=np.array([[v[k] for k in cols] for v in rows])
    ix=[cols.index(name) for name in joint]
    avg=matrix.mean(0)
    boot=resample(matrix[:,ix],np.random.default_rng(261216))
    if np.max(np.ptp(boot,axis=0))>1.e-12:
        z=intervals(avg[ix],boot,joint)
    else:z=dict(scores={k:dict(est=float(avg[j]),se=0.) for k,j in zip(joint,ix)},critical=None,simultaneous=joint)
    for name,value in zip(cols,avg):z['scores'].setdefault(name,dict(est=float(value)))
    z.update(name=obj['name'],audit=obj['audit'],groups=obj['groups'],seed=261216)
    return z


def report(obj):
    return cut_report(obj) if obj['name'].startswith('b2') else cold_report(obj)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--graded',type=Path,default=DATA.parent)
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    for key in args.keys:
        out=report(read(args.graded/DATA.name/(key+'.json.gz')))
        if args.json:
            print(json.dumps(out,indent=2))
            continue
        print(key)
        for name,value in sorted(out['scores'].items()):
            xs=name.split('.')
            if name.endswith('.wall_ms') or (len(xs)==3 and xs[0]=='cold' and '-' not in xs[1] and xs[2] in ('ms','first')):
                print(name,round(value['est'],3))

if __name__=='__main__':main()
