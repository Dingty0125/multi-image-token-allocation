"""Measure the effect of resolving equal distances after one fixed greedy grid prefix."""
from pathlib import Path
import argparse,gzip,json
import numpy as np
from . import mixed
from .grid_ties import contributions
from .panels import intervals,resample
from .strength import flip
from .inference import holm

DATA=Path(__file__).resolve().parents[1]/'data'/'suffix'
KEYS=('sftrain3','sftrain7')
SMOKE=('sfsm3','sfsm7')
WIDTHS=(384,)
RANKS=('G','A','J')
BANKS=('G','A')
ARMS,WIDE=mixed.ARMS,mixed.WIDE
LABELS=tuple(a+b for a in RANKS for b in RANKS)+('GO0','GO1','AO0','AO1','SS')


def direct_column(label):
    assert label in LABELS
    if len(label)==2:return f'384.{label}.B'
    return '384.'+label[0]*2+'.'+label[1:]


DIRECT=tuple(map(direct_column,LABELS))
SPLIT=tuple(f'n4.{t+t}.{a}' for t in BANKS for a in ARMS)
COLS=SPLIT+DIRECT
INDEX={v:i for i,v in enumerate(COLS)}
assert len(COLS)==len(INDEX)==28
NATIVE=tuple(f'384.{t+t}.{a}' for t in BANKS for a in WIDE)
REPLAY=tuple(v for v in SPLIT if '.GG.' in v)
REPEAT=NATIVE[:3]+('384.SS.B',)
LINKS=tuple('direct.'+v for v in NATIVE)+tuple('repeat.'+v for v in REPEAT)+tuple('replay.'+v for v in REPLAY)
assert len(LINKS)==len(set(LINKS))==17
FIELDS=mixed.FIELDS
DIFF=mixed.DIFF+('tie',)
IDS=mixed.IDS+('same',)
FAMILY={'ordinary':(28,261271),'source':(16,261273)}


def native(col):
    assert col in NATIVE
    return col.replace('384.','n4.')


def validate(z,dev=False):
    assert z['name'] in (SMOKE if dev else KEYS)
    assert z['groups']==(1 if dev else 186) and len(z['examples'])==8*z['groups']
    assert tuple(z['columns'])==COLS and tuple(z['links'])==LINKS
    equal=set()
    for i,r in enumerate(z['examples']):
        assert all(type(r[t]) is int for t in mixed.IDS) and type(r['same']) is bool
        assert (r['group'],r['display'],r['prompt'])==(i//8,i//4%2,i%4)
        assert r['slot'] in (0,1) and r['annotated']==i//4%2^(i//2%2)^(i%2)
        if r['same']:equal.add(i)
        for f in FIELDS:assert len(r[f])==len(COLS) and set(r[f])<={0,1}
        delta=r['changes']
        for f in DIFF:assert len(delta[f])==len(LINKS) and set(delta[f])<={0,1}
        for a,b in (('first','tie'),('exact','score'),('literal_other','other')):
            assert all(x<=y for x,y in zip(r[a],r[b],strict=True))
        assert all(not a or not b for a,b in zip(r['score'],r['invalid'],strict=True))
        if not r['same']:assert all(not a or not b for a,b in zip(r['score'],r['other'],strict=True))
        for a,b in (('first_token','sequence'),('length','sequence'),('text','sequence'),
                    ('score','value'),('value','text'),('exact','text'),('cap','trace'),
                    ('sequence','trace'),('tie','trace')):
            assert all(x<=y for x,y in zip(delta[a],delta[b],strict=True))
        for j,k in enumerate(NATIVE):
            for f in ('score','exact','cap','tie'):
                assert delta[f][j]==int(r[f][INDEX[k]]!=r[f][INDEX[native(k)]])
    if not dev:assert equal=={8*g+i for i in range(8) for g in (126,178)}


def read(path):
    z=json.loads(gzip.decompress(path.read_bytes()))
    assert path.name==z['name']+'.json.gz'
    validate(z)
    return z


def reconcile(z,folder=None):
    key='mx'+z['name'][2:]
    root=mixed.DATA if folder is None else folder/'mixed'
    previous=mixed.read(root/(key+'.json.gz'))
    mixed.reconcile(previous,folder)
    for r,p in zip(z['examples'],previous['examples'],strict=True):
        assert all(r[t]==p[t] for t in IDS)
        for j,k in enumerate(REPEAT+REPLAY,len(NATIVE)):
            row=mixed.INDEX[k]
            for f in ('score','exact','cap','tie'):
                assert r['changes'][f][j]==int(r[f][INDEX[k]]!=p[f][row])
    return previous


def choice(label,slot):
    """An ordinary row written in predicted-first coordinates, or a targeted split row."""
    assert slot in (0,1)
    if label in ('GO','AO'):return direct_column(label+str(slot))
    if label.startswith('split.'):
        t,arm=label[6:]
        assert t in BANKS and arm in 'BMCO'
        return 'n4.'+t*2+'.'+arm+('' if arm=='B' else str(slot))
    assert len(label)==2 and label in LABELS
    return direct_column(label[::1-2*slot])


def selection(z,grade):
    assert grade in ('score','exact')
    names=LABELS[:9]+('SS','GO','AO')+tuple('split.'+t+a for t in BANKS for a in 'BMCO')
    rows=z['examples']
    slot=np.array([r['slot'] for r in rows])
    values=np.array([r[grade] for r in rows],dtype=np.int32)
    flags=np.array([r['cap'] for r in rows])|np.array([r['tie'] for r in rows])
    selected={}
    for k in names:
        ix=np.array([INDEX[choice(k,i)] for i in (0,1)])[slot]
        loc=np.arange(len(rows)),ix
        y,u=values[loc],flags[loc]
        selected[k]=np.stack([y,y*(1-u),np.maximum(y,u)],axis=1)
    return selected


def historical(previous,grade):
    out={}
    v=mixed.select(previous)
    for t in 'MC':
        rec=v['f1','GG',t]
        y,u=rec[grade],rec['cap']|rec['tie']
        out['low.'+t]=np.stack([y,y*(1-u),np.maximum(y,u)],axis=1)
    return out


def specifications(kind):
    if kind=='ordinary':
        pairs=('AG-GG','AG-AA','AG-GA','AJ-JJ','AJ-AA','AJ-JA','AA-GG','AA-JJ','AA-SS',
               'AG-SS','AG-GO','AG-AO','AO-GO','JJ-GG')
        rules={name:{name.split('-')[0]:1,name.split('-')[1]:-1} for name in pairs}
    else:
        assert kind=='source'
        # Each physical response gets one coefficient. Eliminate D0 before bounding DA-DG.
        def diff(p,sign=1):return {p+'M':sign,p+'C':-sign}
        rules={'D0':diff('low.'),'DG':diff('split.G'),'DA':diff('split.A'),
               'DG-D0':{**diff('split.G'),**diff('low.',-1)},
               'DA-D0':{**diff('split.A'),**diff('low.',-1)},
               'DA-DG':{**diff('split.A'),**diff('split.G',-1)},
               'MA-MG':{'split.AM':1,'split.GM':-1},'CA-CG':{'split.AC':1,'split.GC':-1}}
    assert 2*len(rules)==FAMILY[kind][0] and all(sum(v.values())==0 for v in rules.values())
    return rules


def tables(z,hist,grade):
    assert all(all(r[t]==p[t] for t in IDS) for r,p in zip(z['examples'],hist['examples'],strict=True))
    v=selection(z,grade)
    v.update(historical(hist,grade))
    prefix=z['name'][-1]+'.'
    out={kind:{prefix+tag:contributions(v,coef) for tag,coef in specifications(kind).items()}
         for kind in FAMILY}
    def y(name):return out['source'][prefix+name][:,0]
    diff=y('DA-DG')
    assert np.array_equal(diff,y('MA-MG')-y('CA-CG'))
    assert np.array_equal(diff,y('DA-D0')-y('DG-D0'))
    return out


def decisions(scores,kind):
    result={}
    for m in '37':
        def plus(*terms):return all(scores[m+'.'+x].get('sim_lo',0)>0 for x in terms)
        def minus(*terms):return all(scores[m+'.'+x].get('sim_hi',0)<0 for x in terms)
        if kind=='ordinary':
            result[m]=dict(AG=plus('AG-GG','AG-AA','AG-GA'),AJ=plus('AJ-JJ','AJ-AA','AJ-JA'),
                           both=plus('AA-GG','AA-JJ'),neutral=plus('JJ-GG'),neutral_down=minus('JJ-GG'))
        else:
            result[m]=dict(G=minus('D0') and plus('DG','DG-D0'),A=minus('D0') and plus('DA','DA-D0'),
                           change=plus('DA-DG') or minus('DA-DG'),
                           opposite=(plus('DA','DA-DG') and minus('DG')) or (minus('DA','DA-DG') and plus('DG')))
    return result


def assess(h,kind,randomize=True):
    size,seed=FAMILY[kind]
    names=list(h)
    data=np.stack(list(h.values()),axis=1)
    assert data.shape==(186,size,3) and np.array_equal(data,np.rint(data))
    mat=data[:,:,0]/8.
    flat=np.ptp(mat,axis=0)==0
    out=intervals(mat.mean(0),resample(mat,np.random.default_rng(seed)),names)
    out.update(seed=seed,groups=186,requests=1488,denominator=1,
               descriptive=[k for k,x in zip(names,flat,strict=True) if x])
    for j,k in enumerate(names):
        z=out['scores'][k]
        y,lo,hi=map(int,data[:,j].sum(0))
        assert lo<=y<=hi and abs(z['est']-y/1488)<1.e-12
        assert ('sim_lo' not in z)==flat[j]
        z.update(net_num=y,lower_num=lo,upper_num=hi)
    if randomize:
        perm=flip(mat,names,seed+1)
        perm['holm']=holm({k:1. if flat[i] else perm['p'][k] for i,k in enumerate(names)})
        for k in out['descriptive']:perm['p'][k]=perm['holm'][k]=None
        out['sign_flip']=perm
    out['decisions']=decisions(out['scores'],kind)
    return out


def directions(rows,grade):
    """Rows have binary grades. Compare six native physical rows and the corresponding chosen allocations."""
    def compare(a,b):
        a,b=map(np.asarray,(a,b))
        assert a.shape==b.shape and a.ndim==1 and np.all((a==0)|(a==1)) and np.all((b==0)|(b==1))
        ab=np.bincount(2*a+b,minlength=4).tolist()
        return dict(neither=ab[0],split_only=ab[1],direct_only=ab[2],both=ab[3])
    y=np.asarray([r[grade] for r in rows],dtype=np.int32)
    all_rows={}
    assigned={}
    for i,key in enumerate(NATIVE):
        a,b=y[:,INDEX[key]],y[:,INDEX[native(key)]]
        rec=compare(a,b)
        assert rec['direct_only']+rec['split_only']==sum(r['changes'][grade][i] for r in rows)
        all_rows[key]=rec
        if key.endswith('.B'):assigned[key]=rec
        elif key.endswith('O0'):
            take=np.asarray([r['slot'] for r in rows])
            a1=np.where(take,y[:,INDEX[key[:-1]+'1']],a)
            b1=np.where(take,y[:,INDEX[native(key[:-1]+'1')]],b)
            assigned[key[:-1]]=compare(a1,b1)
    assert len(all_rows)==6 and len(assigned)==4
    return dict(by_row=all_rows,predicted=assigned)


def old_control(rows,grade):
    """Directional grade changes relative to the earlier GG and SS paths, including batch effects."""
    out={}
    for j,k in enumerate(REPEAT+REPLAY,len(NATIVE)):
        current=np.asarray([r[grade][INDEX[k]] for r in rows],dtype=np.int32)
        change=np.asarray([r['changes'][grade][j] for r in rows],dtype=np.int32)
        old=current^change
        d=np.bincount(2*current+old,minlength=4).tolist()
        assert d[1]+d[2]==change.sum()
        out[k]=dict(neither=d[0],earlier_only=d[1],current_only=d[2],both=d[3])
    return out


def outcomes(z,grade):
    v=selection(z,grade)
    totals={key:int(q[:,0].sum()) for key,q in v.items()}
    pairs={}
    for label in specifications('ordinary'):
        a,b=label.split('-')
        delta=v[a][:,0]-v[b][:,0]
        pairs[label]=dict(win=int((delta==1).sum()),loss=int((delta==-1).sum()),tie=int((delta==0).sum()))
    return dict(totals=totals,changes=pairs,native_disagreement=directions(z['examples'],grade),
                earlier=old_control(z['examples'],grade))


def summary(z):
    validate(z)
    hist=z['examples']
    diff={}
    for kind in ('direct','repeat','replay'):
        cols=[i for i,k in enumerate(LINKS) if k.startswith(kind+'.')]
        diff[kind]=dict(pairs=len(hist)*len(cols),
                **{f:sum(v['changes'][f][i] for v in hist for i in cols) for f in DIFF})
    errors=[r['group'] for r in hist if r['annotated']!=r['slot']]
    return dict(name=z['name'],groups=z['groups'],misses=len(errors),miss_groups=len(set(errors)),
                traces=len(COLS)*len(hist),drift=diff,flags={f:sum(sum(v[f]) for v in hist) for f in FIELDS},
                **{g:outcomes(z,g) for g in ('score','exact')})


def evaluate(folder=None):
    root=DATA if folder is None else folder/'suffix'
    data=[read(root/(key+'.json.gz')) for key in KEYS]
    assert all(all(r[t]==p[t] for t in IDS) for r,p in zip(data[0]['examples'],data[1]['examples'],strict=True))
    hist=[reconcile(z,folder) for z in data]
    out={}
    for grade in ('score','exact'):
        combined={kind:{} for kind in FAMILY}
        for z,h in zip(data,hist,strict=True):
            for kind,rows in tables(z,h,grade).items():combined[kind].update(rows)
        out[grade]={kind:assess(v,kind) for kind,v in combined.items()}
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path)
    print(json.dumps(evaluate(p.parse_args().data),indent=2,allow_nan=False))
