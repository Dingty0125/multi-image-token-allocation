"""Do equally spaced but differently oriented coverage rules give the same answers?"""
from pathlib import Path
import argparse,gzip,json
import numpy as np
from . import mixed
from .panels import intervals,resample
from .strength import flip
from .inference import holm

DATA=Path(__file__).resolve().parents[1]/'data'/'grid'
KEYS=('grtrain3','grtrain7')
SMOKE=('grsm3','grsm7')
WIDTHS=(96,384)
RANKS=('G','H','V','X')
ARMS,WIDE=mixed.ARMS,mixed.WIDE
TIMES=('f1','n1','n4')
DIRECT=tuple(f'{k}.{t}.{a}' for k in WIDTHS for t in RANKS for a in WIDE)
SPLIT=tuple(f'{k}.{t}.{a}' for k in TIMES for t in RANKS for a in ARMS)
COLS=SPLIT+DIRECT
INDEX={v:i for i,v in enumerate(COLS)}
assert len(COLS)==len(INDEX)==108
REPLAY=tuple(v for v in SPLIT if '.G.' in v)
REPEAT=tuple(v for v in DIRECT if '.G.' in v)
LINKS=tuple('direct.'+v for v in DIRECT)+tuple('repeat.'+v for v in REPEAT)+tuple('replay.'+v for v in REPLAY)
assert len(LINKS)==len(set(LINKS))==51
FIELDS=mixed.FIELDS
DIFF=mixed.DIFF+('tie',)
IDS=mixed.IDS+('same',)
FAMILY={'ordinary':(48,261266),'source':(90,261268)}
# All coefficients share denominator four, including single traversals and the S contrast.
COEFF={'Vt':(-2,-2,2,2),'Hz':(-2,2,-2,2),'I':(4,-4,-4,4),'P':(-4,0,4,0)}


def native(col):
    k,tag,arm=col.split('.')
    assert col in DIRECT
    return '.'.join(('n1' if k=='96' else 'n4',tag,arm))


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
        for j,k in enumerate(DIRECT):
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
        for j,k in enumerate(REPEAT+REPLAY,len(DIRECT)):
            row=mixed.INDEX[k.replace('.G.','.GG.')]
            for f in ('score','exact','cap','tie'):
                assert r['changes'][f][j]==int(r[f][INDEX[k]]!=p[f][row])
    return previous


def selection(z,grade):
    assert grade in ('score','exact')
    n=len(z['examples'])
    y=np.array([r[grade] for r in z['examples']],dtype=np.int32)
    uncertain=np.array([r['tie'] for r in z['examples']])|np.array([r['cap'] for r in z['examples']])
    values=np.stack([y,y*(1-uncertain),np.maximum(y,uncertain)],axis=2)
    slot=np.array([r['slot'] for r in z['examples']])
    def take(k,t,a):
        key=f'{k}.{t}.{a}'
        if a=='B':return values[:,INDEX[key],:]
        q=[INDEX[key+str(i)] for i in (0,1)]
        return values[np.arange(n),np.asarray(q)[slot],:]
    return {(k,t,a):take(k,t,a) for t in RANKS for k in WIDTHS+TIMES
            for a in ('BO' if k in WIDTHS else 'BMCO')}


def saliency(mx,grade):
    prior=mixed.select(mx)
    chosen={}
    for k in TIMES:
        for a in 'MC':
            v=prior[k,'SS',a]
            y=v[grade]
            u=v['tie']|v['cap']
            chosen[k,'S',a]=np.stack([y,y*(1-u),np.maximum(y,u)],axis=1)
    return chosen


def specifications(kind):
    """Return a sparse signed numerator for each endpoint. Scale by 1/4 after summing."""
    rules={}
    if kind=='ordinary':
        for a in 'BO':
            for case,levels in [('low',{96:1}),('high',{384:1}),('change',{384:1,96:-1})]:
                for label,weights in COEFF.items():
                    rules[f'{a}.{label}.{case}']={(k,t,a):c*u for k,u in levels.items()
                        for t,c in zip(RANKS,weights,strict=True) if c}
    else:
        assert kind=='source'
        order=RANKS+('S',)
        combos={t:tuple(4*int(u==t) for u in order) for t in RANKS}
        combos.update({t:v+(0,) for t,v in COEFF.items()})
        combos['S-mean']=(-1,-1,-1,-1,4)
        for case,levels in (('low',{'f1':1}),('high',{'n4':1}),('change',{'n4':1,'f1':-1}),
                            ('native',{'n1':1}),('native_change',{'n4':1,'n1':-1})):
            for label,weights in combos.items():
                rules[f'{label}.{case}']={(k,t,a):c*u*w for k,u in levels.items()
                    for t,c in zip(order,weights,strict=True) if c for a,w in [('M',1),('C',-1)]}
    assert len(rules)*2==FAMILY[kind][0] and all(sum(v.values())==0 for v in rules.values())
    return rules


def contributions(selection,weights):
    """Observed, lower and upper numerators. Each marked term may take an adverse grade."""
    row=0
    for key,c in weights.items():
        v=selection[key]
        row=row+c*(v if c>0 else v[:,[0,2,1]])
    assert row.shape[1:]==(3,) and row.shape[0]%8==0
    assert np.all((row[:,1]<=row[:,0])&(row[:,0]<=row[:,2]))
    return row.reshape(-1,8,3).sum(1)


def tables(z,hist,grade):
    assert all(all(r[t]==p[t] for t in IDS) for r,p in zip(z['examples'],hist['examples'],strict=True))
    v=selection(z,grade)
    v.update(saliency(hist,grade))
    prefix=z['name'][-1]+'.'
    return {kind:{prefix+tag:contributions(v,coef) for tag,coef in specifications(kind).items()}
            for kind in FAMILY}


def signs(scores):
    flags={}
    for reader in '37':
        for t in RANKS:
            base=reader+'.'+t+'.'
            for x,y in [('low','change'),('native','native_change')]:
                flags[base+x]=bool(scores[base+x].get('sim_hi',0)<0 and
                        scores[base+'high'].get('sim_lo',0)>0 and scores[base+y].get('sim_lo',0)>0)
    return flags


def assess(h,kind,randomize=True):
    size,seed=FAMILY[kind]
    names=list(h)
    data=np.stack(list(h.values()),axis=1)
    assert data.shape==(186,size,3) and np.array_equal(data,np.rint(data))
    mat=data[:,:,0]/32.
    flat=np.ptp(mat,axis=0)==0
    out=intervals(mat.mean(0),resample(mat,np.random.default_rng(seed)),names)
    out.update(seed=seed,groups=186,requests=1488,denominator=4,
               descriptive=[k for k,x in zip(names,flat,strict=True) if x])
    for j,k in enumerate(names):
        z=out['scores'][k]
        y,lo,hi=map(int,data[:,j].sum(0))
        assert lo<=y<=hi and abs(z['est']-y/5952)<1.e-12
        assert ('sim_lo' not in z)==flat[j]
        z.update(net_num=y,lower_num=lo,upper_num=hi)
    if randomize:
        perm=flip(4*mat,names,seed+1)
        perm['holm']=holm({k:1. if flat[i] else perm['p'][k] for i,k in enumerate(names)})
        for k in out['descriptive']:perm['p'][k]=perm['holm'][k]=None
        out['sign_flip']=perm
    if kind=='source':out['reversal']=signs(out['scores'])
    return out


def directions(rows,grade):
    """Rows have binary grades. Compare all 24 physical rows plus both predicted O subsets."""
    def compare(a,b):
        a,b=map(np.asarray,(a,b))
        assert a.shape==b.shape and a.ndim==1 and np.all((a==0)|(a==1)) and np.all((b==0)|(b==1))
        ab=np.bincount(2*a+b,minlength=4).tolist()
        return dict(neither=ab[0],split_only=ab[1],direct_only=ab[2],both=ab[3])
    y=np.asarray([r[grade] for r in rows],dtype=np.int32)
    all_rows={}
    assigned={}
    for i,key in enumerate(DIRECT):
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
    assert len(all_rows)==24 and len(assigned)==16
    return dict(by_row=all_rows,predicted=assigned)


def old_control(rows,grade):
    """Directional grade changes relative to the earlier GG paths, including batch effects."""
    out={}
    for j,k in enumerate(REPEAT+REPLAY,len(DIRECT)):
        current=np.asarray([r[grade][INDEX[k]] for r in rows],dtype=np.int32)
        change=np.asarray([r['changes'][grade][j] for r in rows],dtype=np.int32)
        old=current^change
        d=np.bincount(2*current+old,minlength=4).tolist()
        assert d[1]+d[2]==change.sum()
        out[k]=dict(neither=d[0],earlier_only=d[1],current_only=d[2],both=d[3])
    return out


def outcomes(z,grade):
    v=selection(z,grade)
    totals={'.'.join(map(str,key)):int(q[:,0].sum()) for key,q in v.items()}
    both={}
    for k in WIDTHS+TIMES:
        for a in ('BO' if k in WIDTHS else 'MC'):
            for x,y in [('V','G'),('X','H'),('H','G'),('X','V')]:
                delta=v[k,x,a][:,0]-v[k,y,a][:,0]
                both[f'{k}.{a}.{x}-{y}']=dict(win=int((delta==1).sum()),loss=int((delta==-1).sum()),
                                                   tie=int((delta==0).sum()))
    return dict(totals=totals,changes=both,native_disagreement=directions(z['examples'],grade),
                earlier_GG=old_control(z['examples'],grade))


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
    root=DATA if folder is None else folder/'grid'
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
