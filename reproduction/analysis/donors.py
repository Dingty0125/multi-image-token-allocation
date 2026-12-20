"""Paired response to switching the provenance of visual vectors on a fixed support."""
from collections import Counter
from pathlib import Path
import argparse,gzip,json
import numpy as np
from .panels import resample,intervals
from .strength import flip
from .inference import holm

DATA=Path(__file__).resolve().parents[1]/'data'/'donors'
STATES=('original','headA','headB','addedA','addedB','bothA','bothB')
POLICIES=('C','O')
SEGMENTS=('head','added','both')
COLUMNS=[s+'.'+j for s in STATES for j in POLICIES]
PRIMARY=('added.C','added.C-O')
METRICS=('score','exact')


def validate(src):
    assert src['name'] in ('dntrain3','dntrain7') and src['columns']==COLUMNS
    assert src['groups']==93 and src['dataset']=='cord' and src['partition']=='train'
    rows=src['examples']
    assert len(rows)==1488
    paired={}
    for i,r in enumerate(rows):
        assert r['block']==i//16 and r['display']==(i//4)%2 and r['prompt']==i%4
        assert r['slot'] in (0,1) and r['annotated']==((i//4)^(i//2)^i)&1
        assert r['pair']==rows[i//8*8]['pair'] and paired.setdefault(r['pair'],r['block'])==r['block']
        for field in METRICS:
            codes=r[field]
            alias=r['equivalent'][field]
            assert len(alias)==4 and all(type(p)==int and p==alias.index(p) for p in alias)
            assert len(codes)==28 and set(codes)<={0,*{sum(1<<i for i,v in enumerate(alias) if v==p) for p in alias}}
        for z in ('cap','tie','first','invalid'):
            assert len(r[z])==28 and set(r[z])<={0,1}
        assert all(u<=v for u,v in zip(r['first'],r['tie']))
        assert all(z==0 or not v for z,v in zip(r['invalid'],r['score']))
        delta=r['drift']
        assert set(delta)=={'text','score','exact'}
        assert all(len(v)==4 and set(v)<={0,1} for v in delta.values())
        assert all(c>=max(a,b) for a,b,c in zip(delta['score'],delta['exact'],delta['text']))
    assert sorted(paired)==list(range(186)) and set(Counter(paired.values()).values())=={2}
    return src


def read(path):
    obj=json.loads(gzip.decompress(path.read_bytes()))
    assert path.name==obj['name']+'.json.gz'
    return validate(obj)


def plan():
    """Integer coefficients for twice each paired contrast. Columns index selected-orientation outputs."""
    basis=dict(zip(COLUMNS,np.eye(14,dtype=np.int16)))
    weights={}
    for s in SEGMENTS:
        for arm in POLICIES:
            weights[s+'.'+arm]=basis[s+'B.'+arm]-basis[s+'A.'+arm]
        weights[s+'.C-O']=weights[s+'.C']-weights[s+'.O']
    for label in ('C','O','C-O'):
        weights['added-head.'+label]=weights['added.'+label]-weights['head.'+label]
    assert len(weights)==12 and len({tuple(v) for v in weights.values()})==12
    return weights


def cube(rows,field):
    return np.array([r[field] for r in rows],dtype=np.int16).reshape(len(rows),2,14)


def values(rows,field):
    z=cube(rows,field)
    # T, rival, donor A, donor B match bits are 1, 2, 4, 8 respectively.
    return ((z>>3)&1)-((z>>2)&1)


def paired(rows,metric):
    mat=np.stack(list(plan().values()),axis=1)
    h=values(rows,metric)
    chosen=np.array([z['slot'] for z in rows])
    return ((h[np.arange(len(rows)),chosen]@mat)/2).reshape(-1,16,12).mean(1)


def uncertainty(rows,metric):
    weights=np.stack(list(plan().values()),axis=1)
    h=values(rows,metric)
    possible=np.array([r['equivalent'][metric][2]!=r['equivalent'][metric][3] for r in rows])
    free=(cube(rows,'cap')|cube(rows,'tie')).astype(bool)&possible[:,None,None]
    assert not h[~possible].any()
    d=np.array([z['slot'] for z in rows])
    y=np.array([z['annotated'] for z in rows])
    n=len(rows);ix=np.arange(n)
    m=int((d!=y).sum())
    orig=h@weights
    fixed=np.where(free,0,h)@weights
    budget=free.astype(np.int16)@np.abs(weights)
    result={}
    for name,u,b in [('directions',orig,0),('both',fixed,budget)]:
        lo=u-b;hi=u+b
        a=lo[ix,y];b=hi[ix,y]
        deltas=np.minimum(lo[ix,1-y]-a,0)
        gains=np.maximum(hi[ix,1-y]-b,0)
        low=(a.sum(0)+np.sort(deltas,axis=0)[:m].sum(0))/(2*n)
        high=(b.sum(0)+np.sort(gains,axis=0)[::-1][:m].sum(0))/(2*n)
        result[name]=np.column_stack((low,high))
    result['flags']=np.column_stack([(fixed-budget)[ix,d].mean(0),(fixed+budget)[ix,d].mean(0)])/2
    obs=orig[ix,d].mean(0)/2
    for z in result.values():
        assert (z[:,0]<=obs+1e-12).all() and (z[:,1]>=obs-1e-12).all()
    return {n:{name:values[j].tolist() for name,values in result.items()} for j,n in enumerate(plan())}


def infer(rows,metric,permutations=True):
    names=list(plan())
    matrix=paired(rows,metric)
    n=len(matrix)
    assert matrix.shape==(93,12)
    if not np.ptp(matrix,axis=0).any():
        out=dict(scores={k:dict(est=float(v),se=0.) for k,v in zip(names,matrix[0])},
                 critical=None,draws=0,simultaneous=names)
    else:
        samples=resample(matrix,np.random.default_rng(261230))
        out=intervals(matrix.mean(0),samples,names)
    out['seed']=261230
    if permutations:
        # The 16-request mean can be a multiple of 1/32. A common scale leaves signs unchanged.
        null=flip(matrix*4,names,261231)
        constant=[k for k,v in zip(names,matrix.T,strict=True) if np.ptp(v)==0]
        adjusted=holm({k:1. if k in constant else p for k,p in null['p'].items()})
        null['holm']={k:None if k in constant else adjusted[k] for k in names}
        null['p']={k:None if k in constant else null['p'][k] for k in names}
        null['descriptive']=constant
        out['symmetry']=null
    bounds=uncertainty(rows,metric)
    for k,v in zip(names,matrix.T,strict=True):
        loo=(v.sum()-v)/(n-1)
        row=out['scores'][k]
        row.update(bounds=bounds[k],positive=int(sum(v>0)),zero=int(sum(v==0)),negative=int(sum(v<0)),
                   leave_one_out=[float(loo.min()),float(loo.max())])
        if np.ptp(v)==0:assert 'sim_lo' not in row
    out['signs']={k:bool(out['scores'][k].get('sim_lo',-1)>0) for k in PRIMARY}
    out['joint']=all(out['signs'].values())
    out['residual']={j:out['scores']['both.'+j]['est']-out['scores']['head.'+j]['est']-
                     out['scores']['added.'+j]['est'] for j in POLICIES}
    return out


def column(r,name):
    return r['slot']*14+COLUMNS.index(name)


def h(bit):
    return int(bool(bit&8))-int(bool(bit&4))


def transition(rows,metric,band,policy):
    counts=Counter()
    direct=set();reverse=set()
    details=Counter();by_block={}
    tied=0
    for row in rows:
        a,b=[row[metric][column(row,band+label+'.'+policy)] for label in 'AB']
        alias=row['equivalent'][metric]
        collision=int(alias[2]==alias[3])
        tied+=collision
        ia,ib=[row['invalid'][column(row,band+label+'.'+policy)] for label in 'AB']
        key=(collision,a,ia,b,ib)
        details[key]+=1
        by_block.setdefault(key,set()).add(row['block'])
        name=''.join({-1:'A',0:'X',1:'B'}[h(bit)] for bit in [a,b])
        counts[name]+=1
        if name=='AB':direct.add(row['block'])
        if name=='BA':reverse.add(row['block'])
    num=sum(v*({'A':-1,'B':1,'X':0}[k[1]]-{'A':-1,'B':1,'X':0}[k[0]]) for k,v in counts.items())
    detail=[dict(equal_donors=bool(z[0]),mask_A=z[1],invalid_A=z[2],mask_B=z[3],invalid_B=z[4],
                 requests=details[z],blocks=len(by_block[z])) for z in sorted(details)]
    return dict(paired_outputs=detail,equal_donors=tied,cells={x+y:counts[x+y] for x in 'ABX' for y in 'ABX'},numerator=num,
                tracking=num/(2*len(rows)) if rows else None,AB_blocks=len(direct),BA_blocks=len(reverse))


def table(rows,field):
    out=dict(n=len(rows),blocks=len({r['block'] for r in rows}))
    levels={}
    for k in COLUMNS:
        bits=[r[field][column(r,k)] for r in rows]
        counts={name:sum(bool(v&mask) for v in bits) for mask,name in [(1,'target'),(2,'rival'),(4,'A'),(8,'B')]}
        invalid=sum(r['invalid'][column(r,k)] for r in rows)
        counts.update(none=bits.count(0),invalid=invalid,multiple=sum(v.bit_count()>1 for v in bits))
        if field=='score':counts['other_valid']=counts['none']-invalid
        levels[k]=counts
    out['levels']=levels
    out['tracking']={s+'.'+p:transition(rows,field,s,p) for s in SEGMENTS for p in POLICIES}
    co=Counter()
    for row in rows:
        left,right=[row[field][column(row,'original.'+p)] for p in POLICIES]
        co[str(left)+','+str(right)]+=1
    out['original_C_then_O']=dict(co)
    return out


def breakdown(rows,metric):
    def clean(r):
        # Fixed parsed subgroup for both scorers. Use this run's original outputs.
        return (r['prompt']%2==0 and r['slot']==r['annotated']
                and len(set(r['equivalent']['score']))==4
                and all(r['score'][column(r,'original.'+a)]&1 for a in POLICIES))
    def distinct(r):return len(set(r['equivalent'][metric]))==4
    conditions={
        'all':lambda r:True,
        'distinct':distinct,
        'original_both_correct_clean':clean
    }
    for bit in (0,1):
        conditions['display'+str(bit)]=lambda r,b=bit:r['display']==b
        conditions['smaller_slot'+str(bit)]=lambda r,b=bit:1-r['slot']==b
        conditions[['hit','miss'][bit]]=lambda r,b=bit:int(r['slot']!=r['annotated'])==b
        conditions[['positive','negative'][bit]]=lambda r,b=bit:r['prompt']%2==b
    return {tag:table([r for r in rows if fn(r)],metric) for tag,fn in conditions.items()}


def report(src,permutations=True):
    rows=src['examples']
    n=len(rows)
    flags={k:sum(sum(r[k]) for r in rows) for k in ('cap','tie','first','invalid')}
    drift={k:sum(sum(r['drift'][k]) for r in rows) for k in ('text','score','exact')}
    out=dict(name=src['name'],questions=n,blocks=src['groups'],generations=n*28,calibration=n*4,
             misses=sum(r['slot']!=r['annotated'] for r in rows),flags=flags,drift=drift)
    for field in METRICS:
        out[field]=infer(rows,field,permutations)
        out[field]['groups']=breakdown(rows,field)
        for k,z in out[field]['groups']['all']['tracking'].items():
            assert abs(z['tracking']-out[field]['scores'][k]['est'])<1.e-12
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=('dntrain3','dntrain7'))
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    for key in args.keys:
        out=report(read(DATA/(key+'.json.gz')))
        if args.json:
            print(json.dumps(out,allow_nan=False))
            continue
        print(key,{k:v for k,v in out.items() if k not in METRICS})
        for field in METRICS:
            x=out[field]
            print(field,x['joint'],x['signs'])
            for term,row in x['scores'].items():
                print(term,*(round(100*row[k],2) if k in row else None for k in ('est','sim_lo','sim_hi')),
                      row['positive'],row['zero'],row['negative'])


if __name__=='__main__':main()
