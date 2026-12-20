"""Per-image priorities as a hidden degree of freedom at equal count and per-key weight."""
import argparse,gzip,json
from pathlib import Path
from collections import Counter
import numpy as np
from . import encoding
from .strength import flip
from .inference import holm
from .panels import intervals,resample

DATA=Path(__file__).resolve().parents[1]/'data'/'mixed'
KEYS=('mxtrain3','mxtrain7')
SMOKE=('mxsm3','mxsm7')
WIDTHS=(96,384)
RANKS=('SS','SG','GS','GG')
WIDE=('B','O0','O1')
ARMS=('B','M0','M1','C0','C1','O0','O1')
SPLIT=tuple(f'{p}.{a}.{v}' for p in ('f1','n1','n4') for a in RANKS for v in ARMS)
DIRECT=tuple(f'{k}.{a}.{v}' for k in WIDTHS for a in RANKS for v in WIDE)
SOLE=('96.S0','96.S1','96.G0','96.G1','384.S0','384.S1')
COLS=SPLIT+DIRECT+SOLE
assert len(COLS)==len(set(COLS))==114
INDEX={v:i for i,v in enumerate(COLS)}
FIELDS=('score','exact','other','literal_other','invalid','cap','first','tie')
DIFF=('text','value','score','exact','length','first_token','sequence','cap','trace')
IDS=('group','display','prompt','slot','annotated')
SEEDS={'direct':261251,'source':261253,'rival':261255}
SIZE={'direct':44,'source':70,'rival':32}
SIZES=(12,48,84,96,192,336,384)


def repeat_indices(key):
    modes=['SS','GG'] if key[-1]=='3' else ['SS']
    return [i for a in modes for i,v in enumerate(SPLIT) if v.split('.')[1]==a]


def links(key):
    return ['direct.'+v for v in DIRECT]+['one.'+v for v in SOLE[-2:]]+[
        'replay.'+COLS[i] for i in repeat_indices(key)]


def validate(z,dev=False):
    key=z['name']
    assert key in (SMOKE if dev else KEYS)
    assert tuple(z['columns'])==COLS and z['links']==links(key)
    assert z['groups']==(1 if dev else 186)
    assert len(z['examples'])==8*z['groups'] and len(z['overlap'])==2*z['groups']
    for i,q in enumerate(z['overlap']):
        assert (q['group'],q['source'])==divmod(i,2)
        assert len(q['intersection'])==len(SIZES)
        assert all(max(2*n-384,0)<=v<=n for n,v in zip(SIZES,q['intersection'],strict=True))
    equal=set()
    for i,r in enumerate(z['examples']):
        g,j=divmod(i,8)
        assert (r['group'],r['display'],r['prompt'])==(g,j//4,j%4)
        assert r['annotated']==(j//4^(j%4)//2^(j%2)) and r['slot'] in (0,1)
        assert all(type(r[t]) is int for t in IDS)
        if r['same']:equal.add(i)
        for field in FIELDS:
            assert len(r[field])==len(COLS) and set(r[field])<={0,1}
        for field in DIFF:
            assert len(r['changes'][field])==len(z['links']) and set(r['changes'][field])<={0,1}
        for a,b in (('first','tie'),('exact','score'),('literal_other','other')):
            assert all(x<=y for x,y in zip(r[a],r[b],strict=True))
        assert all(not x or not y for x,y in zip(r['invalid'],r['score'],strict=True))
        if not r['same']:
            assert all(not x or not y for x,y in zip(r['other'],r['score'],strict=True))
        dr=r['changes']
        for a,b in (('first_token','sequence'),('length','sequence'),('text','sequence'),
                    ('score','value'),('value','text'),('exact','text'),('sequence','trace')):
            assert all(x<=y for x,y in zip(dr[a],dr[b],strict=True))
        for col,v in enumerate(DIRECT):
            k,tail=v.split('.',1)
            left=INDEX[v]
            right=INDEX[('n1.' if k=='96' else 'n4.')+tail]
            for field in ('score','exact','cap'):
                assert dr[field][col]==int(r[field][left]!=r[field][right])
    if not dev:assert equal=={g*8+i for g in [126,178] for i in range(8)}


def read(path):
    z=json.loads(gzip.decompress(path.read_bytes()))
    assert path.name==z['name']+'.json.gz'
    validate(z)
    return z


def reconcile(z,folder=None):
    root=encoding.DATA if folder is None else folder/'encoding'
    hist=encoding.read(root/('eztrain'+z['name'][-1]+'.json.gz'))
    idx=repeat_indices(z['name'])
    for a,b in zip(z['examples'],hist['examples'],strict=True):
        assert all(a[k]==b[k] for k in IDS)
        for j,t in enumerate([INDEX[v] for v in SOLE[-2:]]+idx,len(DIRECT)):
            label=COLS[t]
            if t in idx:
                k,m,arm=label.split('.')
                p=encoding.geo.COLUMNS.index(k+'.'+arm)
                tag='saliency' if m=='SS' else 'spatial'
            else:
                p=22+int(label[-1]);tag='saliency'
            old=b['results'][tag]['joint']
            for field in ('score','exact','cap'):
                assert a['changes'][field][j]==int(a[field][t]!=old[field][p])


def index(k,rank,arm,slot):
    """Assign rank to predicted source first. Only O, M and C also choose an oriented row."""
    assert slot in (0,1)
    if rank=='one':
        assert k in WIDTHS and arm in 'SG' and (arm=='S' or k==96)
        return INDEX[f'{k}.{arm}{slot}']
    assert rank in RANKS and arm in ('BMCO' if k in ('f1','n1','n4') else 'BO')
    tag=rank if slot==0 else rank[::-1]
    a=arm if arm=='B' else arm+str(slot)
    return INDEX[f'{k}.{tag}.{a}']


def cells():
    return ([(k,p,a) for k in WIDTHS for p in RANKS for a in 'BO']
            +[(96,'one','S'),(96,'one','G'),(384,'one','S')]
            +[(r,p,a) for r in ('f1','n1','n4') for p in RANKS for a in 'BMCO'])


def select(z,direction='predicted'):
    positions=[{c:index(*c,s) for c in cells()} for s in (0,1)]
    jr=np.arange(len(z['examples']))
    slot=np.array([r['annotated' if direction=='label' else 'slot'] for r in z['examples']])
    if direction=='reversed':slot=1-slot
    else:assert direction in ('predicted','label')
    cols={k:np.where(slot,positions[1][k],positions[0][k]) for k in positions[0]}
    return {k:{f:np.asarray([r[f][i] for r,i in zip(z['examples'],ii,strict=True)],dtype=np.int32)
               for f in FIELDS} for k,ii in cols.items()}


def ordinary_pairs(k):
    pairs=[((k,'SG',a),(k,p,a)) for a in 'BO' for p in ('SS','GG','GS')]
    pairs+=[((k,'SG','B'),(k,p,'O')) for p in ('SS','SG')]
    pairs+=[((k,'SG',a),(k,'one',t)) for a in 'BO' for t in ('SG' if k==96 else 'S')]
    return pairs


def label(key):
    k,r,a=key
    return f'{k}.'+(f'only{a}' if r=='one' else a+r)


def pairname(left,right):
    assert left[0]==right[0]
    return label(left)+'-'+label(right).split('.')[1]


def route_sensitivity(gain,inverse,error):
    """Sharp worst and best point gaps under a limit on the number of wrong directions."""
    n=len(gain)
    assert len(error)==len(inverse)==n
    yes=np.where(error,inverse,gain)
    no=np.where(error,gain,inverse)
    def curve(sign):
        d=sign*(no-yes)
        return sign*yes.sum()+np.r_[0,np.cumsum(np.sort(np.maximum(d,0))[::-1])]
    low=-curve(-1);high=curve(1)
    b=int(error.sum())
    assert low[b]<=gain.sum()<=high[b]
    i=np.flatnonzero(low<=0)
    a,c=int(gain.sum()),int(inverse.sum())
    q=a/(a-c) if a!=c and a*c<=0 else None
    return dict(selected=a,opposite=c,coin=(a+c)/2,crossing=q,
                both_zero=a==c==0,misses=b,hits_net=int(gain[~error].sum()),
                miss_net=int(gain[error].sum()),reference=int(yes.sum()),
                break_at=int(i[0]) if i.size else None,
                bounds={str(t):[int(low[t]),int(high[t])] for t in (0,b,n//10,n)})



def contrast_table(kind):
    out={}
    if kind=='direct':
        for k in WIDTHS:
            for x,y in ordinary_pairs(k):out[pairname(x,y)]={x:1,y:-1}
    if kind=='rival':
        for k in WIDTHS:
            for a in 'BO':
                for p in ('SS','GS'):
                    x,y=(k,'SG',a),(k,p,a)
                    for tag in ('correct','other'):
                        out[pairname(x,y)+'.'+tag]={x:1,y:-1}
    if kind=='source':
        tests={p:{p:1} for p in RANKS}
        tests.update({p+'-SS':{p:1,'SS':-1} for p in ('SG','GS','GG')})
        tests['interaction']=dict(GG=1,GS=-1,SG=-1,SS=1)
        tests['SG-GS']=dict(SG=1,GS=-1)
        for name,weights in tests.items():
            for term,tags in (('low',{'f1':1}),('high',{'n4':1}),('change',{'n4':1,'f1':-1})):
                out[name+'.'+term]={(r,t,a):b*w*j for r,b in tags.items() for t,w in weights.items()
                                     for a,j in [('M',1),('C',-1)]}
        for r in ('f1','n4'):
            for a in 'MC':
                for p in ('SG','GS'):
                    x,y=(r,p,a),(r,'SS',a)
                    out[pairname(x,y)]={x:1,y:-1}
    assert len(out)*2==SIZE[kind] and all(sum(c.values())==0 for c in out.values())
    return out


def matrices(z,kind,grade,selected=None):
    selected=select(z) if selected is None else selected
    use=np.array([kind!='rival' or not r['same'] for r in z['examples']])
    assert len(use)==1488 and np.all(use.reshape(-1,8)==use.reshape(-1,8)[:,:1])
    n=int(use.sum())
    assert n==(1472 if kind=='rival' else 1488)
    alt='other' if grade=='score' else 'literal_other'
    cols={};bounds={}
    for key,weights in contrast_table(kind).items():
        field=alt if key.endswith('.other') else grade
        x=lo=hi=0
        for tag,c in weights.items():
            obs=selected[tag]
            v=obs[field][use]
            free=(obs['tie']|obs['cap'])[use]
            x=x+c*v
            lo=lo+np.where(free,min(c,0),c*v)
            hi=hi+np.where(free,max(c,0),c*v)
        assert np.all((lo<=x)&(x<=hi))
        name=z['name'][-1]+'.'+key
        cols[name]=x.reshape(-1,8).mean(1)
        bounds[name]=[int(lo.sum()),int(hi.sum())]
    return cols,bounds


def assess(data,kind,grade,selected=None,randomize=True):
    assert [z['name'] for z in data]==list(KEYS)
    x,y=data
    assert all(all(a[i]==b[i] for i in IDS+('same',)) for a,b in zip(x['examples'],y['examples'],strict=True))
    cols={};bounds={}
    for i,z in enumerate(data):
        f,w=matrices(z,kind,grade,None if selected is None else selected[i])
        cols.update(f);bounds.update(w)
    seed=SEEDS[kind]
    keys=list(cols)
    mat=np.column_stack(list(cols.values()))
    n,p=mat.shape
    assert n==(184 if kind=='rival' else 186) and p==SIZE[kind]
    flat=np.ptp(mat,axis=0)==0
    z=intervals(mat.mean(0),resample(mat,np.random.default_rng(seed)),keys)
    z.update(seed=seed,groups=n,unstable_net=bounds,descriptive=[k for k,u in zip(keys,flat,strict=True) if u])
    if randomize:
        r=flip(mat,keys,seed+1)
        r['holm']=holm({k:1.0 if flat[i] else r['p'][k] for i,k in enumerate(keys)})
        for k in z['descriptive']:r['holm'][k]=r['p'][k]=None
        z['sign_flip']=r
    for j,key in enumerate(keys):
        row=z['scores'][key]
        count=int(round(mat[:,j].sum()*8))
        assert abs(count/(8*n)-row['est'])<1.e-12
        assert ('sim_lo' not in row)==flat[j]
        assert bounds[key][0]<=count<=bounds[key][1]
        row['net_count']=count
    z['decisions']=decisions(z['scores'],kind)
    return z


def decisions(x,kind):
    out={}
    for m in '37':
        def plus(t):return x[m+'.'+t].get('sim_lo',-1)>0
        def minus(t):return x[m+'.'+t].get('sim_hi',1)<0
        if kind=='source':
            for tag in RANKS:
                out[m+'.'+tag]=minus(tag+'.low') and plus(tag+'.high') and plus(tag+'.change')
            continue
        for k in WIDTHS:
            for a in 'BO':
                prefix=f'{k}.{a}SG'
                names=[pairname((k,'SG',a),(k,p,a)) for p in ('SS','GG','GS')]
                if kind=='direct':
                    single=[(k,'one',t) for t in ('SG' if k==96 else 'S')]
                    out[m+'.'+prefix]=dict(common=all(map(plus,names[:2])),reverse=plus(names[2]),
                        directed=all(map(plus,names)),sole=all(plus(pairname((k,'SG',a),r)) for r in single))
                else:
                    for t in (names[0],names[2]):out[m+'.'+t]=plus(t+'.correct') and minus(t+'.other')
    return out


def explanation(z,c,r,grade):
    wrong=np.array([e['slot']!=e['annotated'] for e in z['examples']])
    distinct=np.array([not e['same'] for e in z['examples']])
    rival='other' if grade=='score' else 'literal_other'
    pos={};envelope={};moves={}
    for cell,v in c.items():
        pos[label(cell)]={k:int(u.sum()) for k,u in v.items()}
        pos[label(cell)]['miss_correct']=int(v[grade][wrong].sum())
        pos[label(cell)]['distinct_correct']=int(v[grade][distinct].sum())
        pos[label(cell)]['distinct_rival']=int(v[rival][distinct].sum())
    for k in WIDTHS:
        for x,y in ordinary_pairs(k):
            key=pairname(x,y)
            a=c[x][grade]-c[y][grade]
            b=r[x][grade]-r[y][grade]
            envelope[key]=route_sensitivity(a,b,wrong)
            if x[2]=='B' and y==(k,'GS','B'):
                assert np.array_equal(a,-b) and envelope[key]['coin']==0
            if y[1] in ('SS','GS') and x[2]==y[2]:
                def state(j):
                    correct=c[j][grade][distinct]
                    other=c[j][rival][distinct]
                    assert not np.any(correct & other)
                    return np.where(correct,0,np.where(other,1,2))
                idx=3*state(y)+state(x)
                mat=np.bincount(idx,minlength=9).reshape(3,3)
                na=np.bincount(idx,weights=c[x]['invalid'][distinct],minlength=9).reshape(3,3)
                nb=np.bincount(idx,weights=c[y]['invalid'][distinct],minlength=9).reshape(3,3)
                assert not na[:,:2].any() and not nb[:2].any()
                assert mat.sum()==1472
                moves[key]=dict(count=mat.tolist(),invalid_before=nb.astype(int).tolist(),invalid_after=na.astype(int).tolist())
    return dict(arms=pos,direction=envelope,transitions=moves)


def summary(z):
    validate(z)
    rows=z['examples']
    cols={}
    for j,key in enumerate(z['links']):
        cols[key]={k:sum(t['changes'][k][j] for t in rows) for k in DIFF}
    bytype={}
    for a in ('direct','one','replay'):
        tags=[v for t,v in cols.items() if t.startswith(a+'.')]
        bytype[a]=dict(pairs=len(tags)*len(rows),**{k:sum(v[k] for v in tags) for k in DIFF})
    overlaps={}
    for j,n in enumerate(SIZES):
        drops=[n-r['intersection'][j] for r in z['overlap']]
        overlaps[str(n)]=dict(mean=float(np.mean(drops)),min=min(drops),max=max(drops),total=sum(drops))
    q=select(z);s=select(z,'reversed')
    misses=[t['group'] for t in rows if t['slot']!=t['annotated']]
    return dict(name=z['name'],groups=z['groups'],misses=len(misses),miss_groups=len(set(misses)),
                traces=len(COLS)*len(rows),drift=bytype,comparisons=cols,replacements=overlaps,
                flags={k:sum(sum(t[k]) for t in rows) for k in FIELDS},
                **{g:explanation(z,q,s,g) for g in ('score','exact')})


def evaluate(folder=None):
    root=DATA if folder is None else folder/'mixed'
    data=[read(root/(key+'.json.gz')) for key in KEYS]
    for z in data:reconcile(z,folder)
    selected=[select(z) for z in data]
    return {g:{kind:assess(data,kind,g,selected) for kind in SIZE} for g in ('score','exact')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graded',type=Path)
    p.add_argument('--json',action='store_true')
    a=p.parse_args()
    out=evaluate(a.graded)
    if a.json:print(json.dumps(out,indent=2,allow_nan=False))
    else:
        for g,z in out.items():
            for tag,w in z.items():print(g,tag,w['decisions'])


if __name__=='__main__':main()
