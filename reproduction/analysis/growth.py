"""One-sided support growth at fixed nominal sums on the additional 186 receipt pairs."""
from collections import Counter
from itertools import product
import argparse
import gzip
import json
import math
from pathlib import Path
import numpy as np
from .panels import intervals
from .inference import holm

DATA=Path(__file__).resolve().parents[1]/'data'/'growth'
KEYS=['growtrain3','growtrain7']
READS=('B','M','C','O')
STATES=('LL','HL','LH','HH')
MEASURES=('score','exact')
MARKS=MEASURES+('other','literal_other','cap','first','later','invalid')
TERMS=('sL','sH','rL','rH','s','r','i','h')
MAIN=[a+'.'+k for a in (*READS,'D') for k in TERMS]+['O-C.rH','M-B.rH','D.s-r']
RIVAL=['C.rival.rH','O.rival.rH','C-O.rival.rH']
FAMILY=MAIN+RIVAL
SEED=261234


def key(state,d,arm):
    # Coalesce the identical B computations across mirrored assignments.
    if arm=='B' and d:
        state=state[::-1]
        d=0
    return state+'.'+str(d)+'.'+arm


CORE=list(dict.fromkeys(key(*z) for z in product(STATES,(0,1),READS)))
SUPPLEMENT=[f'{q}.{d}.{a}' for d,a,q in product((0,1),'CO',('A','open'))]
COLUMNS=CORE+SUPPLEMENT
ACCESS=[a+'.'+state+'.'+k for k in ('correct','rival') for a in 'CO' for state in ('A-HL','HH-A')]
EQUAL=[a+'.'+x for a in ('even','tilted') for x in ('selected','other','difference')]
ANCHORS=[v for v in COLUMNS if v[:2] in ('LL','HH')]
POS={k:j for j,k in enumerate(COLUMNS)}


def validate(src):
    assert src['name'] in KEYS and src['groups']==186 and src['dataset']=='cord'
    assert len(CORE)==28 and len(COLUMNS)==36 and src['columns']==COLUMNS and src['anchors']==ANCHORS and len(ANCHORS)==14
    assert len(src['examples'])==1488 and src['partition']=='train'
    for i,v in enumerate(src['examples']):
        f,j=divmod(i%8,4)
        assert (v['group'],v['display'],v['prompt'])==(i//8,f,j)
        assert v['slot'] in (0,1) and v['annotated']==f^(j//2)^(j%2)
        for k in MARKS:assert len(v[k])==36 and set(v[k])<={0,1}
        assert set(v['drift'])=={'text','length','score','exact','other','literal_other'}
        assert len(v['old_flag'])==14 and set(v['old_flag'])<={0,1}
        assert all(len(a)==4 and set(a)<={0,1} for a in v['open_drift'].values())
        assert set(v['open_drift'])=={'tokens','length','text','score','exact','other','literal_other'}
        for z in v['drift'].values():assert len(z)==14 and set(z)<={0,1}
        for s,t,flag in [('score','other','same_total'),('exact','literal_other','literal_same')]:
            assert type(v[flag])==bool and v[flag]==src['examples'][8*v['group']][flag]
            if v[flag]:assert v[s]==v[t]
            else:assert all(x+y<=1 for x,y in zip(v[s],v[t]))
        assert all(not (x and (y or z)) for x,y,z in zip(v['invalid'],v['score'],v['other']))
    assert sum(v['same_total'] for v in src['examples'])==16
    return src


def read(path):
    obj=validate(json.loads(gzip.decompress(path.read_bytes())))
    assert path.name==obj['name']+'.json.gz'
    return obj


def raw(v,field,direction='slot'):
    assert direction in ('slot','annotated','reverse')
    d=1-v['slot'] if direction=='reverse' else v[direction]
    return {a:[v[field][POS[key(b,d,a)]] for b in STATES] for a in READS}


def increments(z):
    ll,hl,lh,hh=z
    sl,sh,rl,rh=hl-ll,hh-lh,lh-ll,hh-hl
    a,b=(sl+sh)/2,(rl+rh)/2
    assert sh-sl==rh-rl and a+b==hh-ll and a-b==hl-lh
    return dict(zip(TERMS,(sl,sh,rl,rh,a,b,sh-sl,hh-ll)))


def effects(v,field,direction='slot'):
    left=raw(v,field,direction)
    right=raw(v,'other' if field=='score' else 'literal_other',direction)
    left['D']=[x-y for x,y in zip(left['M'],left['C'])]
    d={a+'.'+k:w for a,t in left.items() for k,w in increments(t).items()}
    d['O-C.rH']=d['O.rH']-d['C.rH']
    d['M-B.rH']=d['M.rH']-d['B.rH']
    d['D.s-r']=d['D.s']-d['D.r']
    for a in ('C','O'):
        d[a+'.rival.rH']=0 if v['same_total'] else right[a][3]-right[a][1]
    d['C-O.rival.rH']=d['C.rival.rH']-d['O.rival.rH']
    assert list(d)==FAMILY and len(d)==46
    assert all(d['D.'+k]==d['M.'+k]-d['C.'+k] for k in TERMS)
    return list(d.values())


def matrix(src,field,direction='slot'):
    assert field in MEASURES
    rows=src['examples']
    n=src['groups']
    assert len(rows)==8*n and all(x['group']==i//8 for i,x in enumerate(rows))
    denom=np.array([not r['same_total'] for r in rows],dtype=int).reshape(n,8)
    assert (denom==denom[:,0,None]).all()
    good=denom[:,0]
    values=np.array([effects(v,field,direction) for v in rows],float).reshape(n,8,46).mean(1)
    assert (values[good==0,len(MAIN):]==0).all()
    assert np.array_equal(values*16,np.rint(16*values))
    return values,good


def mean(values,ok):
    z=values.mean(0)
    z[len(MAIN):]=values[:,len(MAIN):].sum(0)/ok.sum()
    return z


def resample(values,ok,n_draws=10000,boundary=len(MAIN),seed=SEED):
    g=np.random.default_rng(seed)
    n,p=values.shape
    assert np.all(values[ok==0,boundary:]==0)
    out=np.empty((n_draws,p))
    for start in range(0,n_draws,200):
        ix=g.integers(n,size=(min(200,n_draws-start),n))
        sums=values[ix].sum(1)
        denom=ok[ix].sum(1)
        assert denom.min()>0
        sums[:,:boundary]/=n
        sums[:,boundary:]/=denom[:,None]
        out[start:start+len(ix)]=sums
    return out


def symmetric(v,flat,n_draws=99999,names=FAMILY,seed=SEED+1):
    g=np.random.default_rng(seed)
    a=v*16
    assert np.array_equal(a,np.rint(a))
    obs=abs(a.sum(0))
    hits=np.ones(len(names),int)
    for start in range(0,n_draws,500):
        flips=g.integers(2,size=(min(500,n_draws-start),len(v)))*2.-1.
        hits+=(abs(flips@a)>=obs).sum(0)
    prob={name:(1. if flat[i] else float(hits[i]/(n_draws+1))) for i,name in enumerate(names)}
    adjust=holm(prob)
    return dict(seed=seed,draws=n_draws,
                raw={k:None if f else prob[k] for k,f in zip(names,flat)},
                holm={k:None if f else adjust[k] for k,f in zip(names,flat)})


def verdict(scores):
    def pos(k):return scores[k].get('sim_lo',-9)>0
    def neg(k):return scores[k].get('sim_hi',9)<0
    harm=bool(neg('C.rH') and pos('C.rival.rH'))
    smaller=bool(pos('O-C.rH') and pos('C-O.rival.rH'))
    return dict(harm=harm,attenuation=harm and smaller,
                opposite=bool(pos('C.sH') and neg('C.rH')),
                opposite_both_orders=bool(pos('C.sH') and pos('C.sL') and neg('C.rH') and neg('C.rL')),
                larger_selected_contribution=bool(pos('D.s') and pos('D.s-r')),
                larger_other_contribution=bool(pos('D.r') and neg('D.s-r')),
                supported_increase_via_selected=bool(pos('D.h') and pos('D.s') and pos('D.s-r')),
                supported_increase_via_other=bool(pos('D.h') and pos('D.r') and neg('D.s-r')))


def assess(src,field,permutations=True):
    v,ok=matrix(src,field)
    avg=mean(v,ok)
    flat=np.r_[np.ptp(v[:,:len(MAIN)],axis=0),np.ptp(v[ok==1,len(MAIN):],axis=0)]==0
    if flat.all():
        z=dict(critical=None,scores={k:dict(est=float(x),se=0.) for k,x in zip(FAMILY,avg)},
               simultaneous=list(FAMILY),draws=0)
    else:z=intervals(avg,resample(v,ok),FAMILY)
    z['seed']=SEED
    z['descriptive']=[k for k,f in zip(FAMILY,flat) if f]
    if permutations:z['flip']=symmetric(v,flat)
    z['verdict']=verdict(z['scores'])
    for i,(k,r) in enumerate(z['scores'].items()):
        assert flat[i]==('sim_hi' not in r)
        r['groups']=int(len(ok) if i<len(MAIN) else ok.sum())
        r['net']=float(v[:,i].sum()*8)
        assert abs(r['est']*r['groups']*8-r['net'])<1.e-8
    w,ok1=matrix(src,field,'annotated')
    assert np.array_equal(ok1,ok)
    z['diagnostic']={k:float(x) for k,x in zip(FAMILY,mean(w,ok))}
    return z


def companion(v,field,access):
    d=v['slot']
    left=raw(v,field)
    rival='other' if field=='score' else 'literal_other'
    if not access:
        vals=[]
        for a,b in [('B','C'),('M','O')]:
            start=left[a][1]
            x,y=left[b][3],left[a][3]
            vals.extend([x-start,y-start,x-y])
        return vals
    vals=[]
    for q in (field,rival):
        x=raw(v,q)
        for a in 'CO':
            mid=v[q][POS[f'A.{d}.{a}']]
            if q==rival and v['same_total']:vals.extend([0,0])
            else:vals.extend([mid-x[a][1],x[a][3]-mid])
    return vals


def supplement(src,field,access,permutations=True):
    names,bound,seed=(ACCESS,4,261236) if access else (EQUAL,6,261238)
    rows=src['examples']
    ok=np.asarray([not x['same_total'] for x in rows[::8]],int)
    v=np.asarray([companion(r,field,access) for r in rows],float).reshape(len(ok),8,-1).mean(1)
    avg=v.mean(0)
    if access:
        avg[bound:]=v[ok==1,bound:].mean(0)
        d=np.r_[np.ptp(v[:,:bound],axis=0),np.ptp(v[ok==1,bound:],axis=0)]
    else:d=np.ptp(v,axis=0)
    flat=d==0
    if flat.all():
        out=dict(critical=None,scores={k:dict(est=float(x),se=0.) for k,x in zip(names,avg)},
                 simultaneous=list(names),draws=0)
    else:out=intervals(avg,resample(v,ok,boundary=bound,seed=seed),names)
    out.update(seed=seed,descriptive=[k for k,f in zip(names,flat) if f])
    if permutations:out['flip']=symmetric(v,flat,names=names,seed=seed+1)
    for i,(k,val) in enumerate(out['scores'].items()):
        assert flat[i]==('sim_hi' not in val)
        val.update(net=float(8*v[:,i].sum()),groups=int(len(ok) if i<bound else ok.sum()))
    if access:
        by_arm={}
        for a in 'CO':
            x=out['scores'][a+'.HH-A.correct']
            y=out['scores'][a+'.HH-A.rival']
            by_arm[a]=bool(x.get('sim_hi',1)<0 and y.get('sim_lo',-1)>0)
            for measure,label in ((field,'correct'),('other' if field=='score' else 'literal_other','rival')):
                seq=[r[measure][POS[f"open.{r['slot']}.{a}"]]-r[measure][POS[f"A.{r['slot']}.{a}"]]
                     for r in rows if label=='correct' or not r['same_total']]
                out['scores'][a+'.HH-A.'+label]['open_repeat']=sum(seq)/len(seq)
        out['joint_loss']=by_arm
    else:
        for j in ('even','tilted'):
            x,y,z=(out['scores'][j+'.'+q] for q in ('selected','other','difference'))
            out[j+'_opposite']=bool((x.get('sim_lo',-1)>0 and y.get('sim_hi',1)<0 and z.get('sim_lo',-2)>0) or
                                    (x.get('sim_hi',1)<0 and y.get('sim_lo',-1)>0 and z.get('sim_hi',2)<0))
    return out


def map_coeffs(slot):
    # Build the linear coefficient of each unique response, including aliases across orientations.
    def all_effects(v):
        return effects(v,'score')+companion(v,'score',True)+companion(v,'score',False)
    obs=[]
    for i in range(len(COLUMNS)):
        vals=[int(j==i) for j in range(len(COLUMNS))]
        obs.append(all_effects(dict(slot=slot,same_total=False,score=vals,other=vals)))
    return np.array(obs)


def sensitivity(src,field):
    cols=FAMILY+ACCESS+EQUAL
    is_rival=np.array(['rival' in k for k in cols])
    n=len(src['examples'])
    totals=np.zeros((3,len(cols)))
    flags=np.asarray([[x or y or z for x,y,z in zip(r['cap'],r['first'],r['later'])]
                      for r in src['examples']],bool)
    historical=np.asarray([r['old_flag'] for r in src['examples']],bool)
    anchors=[POS[k] for k in ANCHORS]
    slots=np.asarray([v['slot'] for v in src['examples']])
    good=np.asarray([not v['same_total'] for v in src['examples']],bool)
    for name,rival in [(field,False),('other' if field=='score' else 'literal_other',True)]:
        y=np.asarray([v[name] for v in src['examples']])
        bad=flags.copy()
        drift=np.asarray([v['drift'][name] for v in src['examples']],bool)
        bad[:,anchors]|=historical|drift
        if rival:
            y=y*good[:,None]
            bad&=good[:,None]
        for slot in range(2):
            active=slots==slot
            coef=map_coeffs(slot)[:,is_rival==rival]
            plus,minus=np.maximum(coef,0),np.minimum(coef,0)
            v,mask=y[active],bad[active]
            low=v*(~mask)
            hi=low+mask
            totals[:,is_rival==rival]+=np.stack([(v@coef).sum(0),(low@plus+hi@minus).sum(0),
                                                  (hi@plus+low@minus).sum(0)])
    result={}
    for k,(obs,low,hi) in zip(cols,totals.T):
        assert low<=obs<=hi
        result[k]=dict(n=int(good.sum()) if 'rival' in k else n,net=float(obs),lower=float(low),upper=float(hi))
    return result


def tabulate(rows,field,direction='slot'):
    vals={a:{b:Counter() for b in STATES} for a in READS}
    trans=Counter()
    rival='other' if field=='score' else 'literal_other'
    for v in rows:
        ans=raw(v,field,direction)
        other=raw(v,rival,direction)
        for a,b in product(READS,STATES):
            k=STATES.index(b)
            cells=vals[a][b]
            cells['count']+=1
            cells['correct']+=ans[a][k]
            if not v['same_total']:
                cells['unequal']+=1
                cells['hit']+=ans[a][k]
                cells['rival']+=other[a][k]
                cells['neither']+=1-ans[a][k]-other[a][k]
        if v['same_total']:continue
        def label(a,j):
            if ans[a][j]:return 'correct'
            return 'rival' if other[a][j] else 'neither'
        fail=raw(v,'invalid',direction)
        for arm in ('C','O'):
            trans[arm+'.'+label(arm,1)+'-'+label(arm,3)]+=1
            def extended(i):
                return 'invalid' if fail[arm][i] else label(arm,i)
            trans['extended.'+arm+'.'+extended(1)+'-'+extended(3)]+=1
    for a in ('C','O'):
        for prefix,labels in [('',('correct','rival','neither')),('extended.',('correct','rival','neither','invalid'))]:
            for x,y in product(labels,repeat=2):trans.setdefault(prefix+a+'.'+x+'-'+y,0)
    return dict(readings=vals,HL_to_HH=trans)


def report(src,permutations=True):
    rows=src['examples']
    out=dict(name=src['name'],groups=src['groups'],route_hits=sum(r['slot']==r['annotated'] for r in rows),
             flags={k:sum(sum(r[k]) for r in rows) for k in ('first','later','cap','invalid')},
             drift={k:sum(sum(r['drift'][k]) for r in rows) for k in ('text','score','exact')})
    out['drift']['comparisons']=14*len(rows)
    out['drift']['length']=sum(sum(v['drift']['length']) for v in rows)
    out['open_drift']={k:sum(sum(r['open_drift'][k]) for r in rows) for k in rows[0]['open_drift']}
    out['open_drift']['comparisons']=4*len(rows)
    for field in MEASURES:
        z=assess(src,field,permutations)
        sel=tabulate(rows,field)
        z.update(selected=sel,annotated=tabulate(rows,field,'annotated'),
                 hits=tabulate([r for r in rows if r['slot']==r['annotated']],field),
                 misses=tabulate([r for r in rows if r['slot']!=r['annotated']],field))
        z['strata']={key:[tabulate([r for r in rows if measure(r)==i],field) for i in range(2)]
                   for key,measure in [('negative',lambda v:v['prompt']%2),('expanded_slot',lambda v:1-v['slot'])]}
        z['access']=supplement(src,field,True,permutations)
        z['equal_addition']=supplement(src,field,False,permutations)
        z['sensitivity']=sensitivity(src,field)
        for t in (z,z['access'],z['equal_addition']):
            for k,v in t['scores'].items():
                assert v['net']==z['sensitivity'][k]['net']
        for k,arm in [('O','O'),('C','C')]:
            for name,f in [('correct',''),('rival','.rival')]:
                parts=z['access']['scores']
                assert z['scores'][arm+f+'.rH']['net']==sum(parts[k+'.'+w+'.'+name]['net'] for w in ('A-HL','HH-A'))
        out[field]=z
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--graded',type=Path,default=DATA.parent)
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    for key0 in args.keys:
        z=report(read(args.graded/DATA.name/(key0+'.json.gz')))
        if args.json:
            print(json.dumps(z,indent=2))
            continue
        print(key0,z['score']['verdict'],z['drift'])
        for k,v in z['score']['scores'].items():
            print(k,*(round(100*v[t],3) if t in v else '-' for t in ('est','sim_lo','sim_hi')))


if __name__=='__main__':main()
