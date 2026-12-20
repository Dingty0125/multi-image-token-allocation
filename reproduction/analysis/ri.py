"""Reconstruct the finite menu, comparison to a query-dependent priority and paired uncertainty."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
from . import mixed as mx
from .shared import BAL,DIRECTED,MENUS,choose,shared,minus
from .strength import flip
from .inference import holm
from .panels import intervals,resample

DATA=Path(__file__).resolve().parents[1]/'data'/'ri'
KEYS=('ritrain3','ritrain7')
SMOKE=('rism3','rism7')
WIDTHS=(96,384)
FORMS=('A','W')
OTHER=('SO0','SO1','RO0','RO1','Pool')
RANKS=BAL+OTHER
BASE=tuple(f'{k}.{t}' for k in WIDTHS for t in RANKS+(('R0','R1') if k==96 else ()))
EXTRA=('384.R0','384.R1','Full')
READS=BASE+EXTRA
REPEAT=tuple(f'{k}.{t}' for k in WIDTHS for t in ('SS','SG','GS','GG','SO0','SO1'))
NATIVE=tuple(f'{k}.{t}' for k in WIDTHS for t in ('RR','RO0','RO1'))
TIMES=('f1','n1','n4')
SPLIT=tuple(f'{t}.{a}' for t in TIMES for a in mx.ARMS)
COLS=tuple(f'{w}.{u}' for w in FORMS for u in READS)+SPLIT
LINKS=tuple('repeat.'+v for v in REPEAT)+tuple('native.'+v for v in NATIVE)+tuple('word.'+v for v in READS)
INDEX={k:i for i,k in enumerate(COLS)}
assert len(INDEX)==len(COLS)==87 and len(LINKS)==len(set(LINKS))==51
FIELDS=mx.FIELDS
DIFF=mx.DIFF+('tie',)
IDS=mx.IDS+('same',)
FAMILIES={'ordinary':(48,261257),'split':(30,261259),'word':(80,261261)}
PAIRS=(('RR','SS'),('RR','GG'),('RR','Pool'),('RG','RR'),('RG','GG'),('RG','GR'),
       ('SR','SS'),('SR','RR'),('SR','RS'),('SG','RR'),('RO','RR'),('RO','SO'))


def displayed(label):
    k,t=label.split('.')
    if t in BAL:return f'{k}.{t}.B'
    assert t in ('SO0','SO1')
    return k+'.SS.'+t[1:]


def reverse_map(label):
    k,t=label.split('.')
    assert t in ('RR','RO0','RO1')
    return ('n1.' if k=='96' else 'n4.')+('B' if t=='RR' else t[1:])


def validate(z,dev=False):
    assert z['name'] in (SMOKE if dev else KEYS)
    assert z['groups']==(1 if dev else 186)
    assert tuple(z['columns'])==COLS and tuple(z['links'])==LINKS
    n=z['groups']*8
    assert len(z['examples'])==n and len(z['movement'])==n//2
    same=set()
    for i,r in enumerate(z['examples']):
        assert (r['group'],r['display'],r['prompt'])==(i//8,i//4%2,i%4)
        assert r['slot'] in (0,1) and r['annotated']==i//4%2^(i//2%2)^(i%2)
        assert all(type(r[t]) is int for t in mx.IDS) and type(r['same']) is bool
        if r['same']:same.add(i)
        if i%2:
            p=z['examples'][i-1]
            assert r['slot']+p['slot']==r['annotated']+p['annotated']==1 and r['same']==p['same']
            assert r['pool'][2:]==p['pool'][2:] and r['duplicates'][2:]==p['duplicates'][2:]
        for k,v,c in zip(WIDTHS*2,r['pool'],r['duplicates'],strict=True):
            assert type(v) is int and 0<=v<=k and type(c) is int and 0<=c<(16 if k==96 else 14)
        for t in FIELDS:
            assert len(r[t])==len(COLS) and set(r[t])<={0,1}
        for t in DIFF:
            assert len(r['changes'][t])==len(LINKS) and set(r['changes'][t])<={0,1}
        for x,y in (('first','tie'),('exact','score'),('literal_other','other')):
            assert all(a<=b for a,b in zip(r[x],r[y],strict=True))
        assert not any(a and (b or c) for a,b,c in zip(r['invalid'],r['score'],r['other'],strict=True))
        if not r['same']:assert not any(a and b for a,b in zip(r['score'],r['other'],strict=True))
        for x,y in (('text','sequence'),('value','text'),('score','value'),('exact','text'),
                    ('length','sequence'),('first_token','sequence'),('sequence','trace'),('tie','trace'),('cap','trace')):
            assert all(a<=b for a,b in zip(r['changes'][x],r['changes'][y],strict=True))
        for j,name in enumerate(LINKS):
            t,label=name.split('.',1)
            if t=='repeat':continue
            idx=INDEX['A.'+label]
            alt=INDEX[reverse_map(label) if t=='native' else 'W.'+label]
            for k in ('score','exact','cap','tie'):
                assert r['changes'][k][j]==int(r[k][idx]!=r[k][alt])
    if not dev:assert same=={8*g+i for g in (126,178) for i in range(8)}
    for i,r in enumerate(z['movement']):
        assert (r['group'],r['display'],r['cue'])==(i//4,i//2%2,i%2)
        for width,m in zip(WIDTHS*2,r['A'],strict=True):
            assert type(m) is int and 0<=m<=width
        assert r['W']==[0]*4 and 0<=r['relevance']<=768
        assert len(r['exchange'])==2 and 0<=r['exchange'][0]<r['exchange'][1]<r['length']
    return z


def read(path):
    z=validate(json.loads(gzip.decompress(path.read_bytes())))
    assert path.name==z['name']+'.json.gz'
    return z


def reconcile(z,folder=None):
    root=DATA.parent if folder is None else folder
    hist=mx.read(root/'mixed'/('mxtrain'+z['name'][-1]+'.json.gz'))
    original=mx.encoding.read(root/'encoding'/('eztrain'+z['name'][-1]+'.json.gz'))
    for r,h,e in zip(z['examples'],hist['examples'],original['examples'],strict=True):
        assert all(r[k]==h[k] for k in IDS) and all(r[k]==e[k] for k in mx.IDS)
        for field in ('score','exact','cap','tie'):
            for j,key in enumerate(REPEAT):
                ix=mx.INDEX[displayed(key)]
                assert r['changes'][field][j]==int(r[field][INDEX['A.'+key]]!=h[field][ix])
            if field=='tie':continue
            for j,t in enumerate(('Full','384.R0','384.R1'),21):
                assert r[field][INDEX['A.'+t]]==e['results']['saliency']['joint'][field][j]
    return hist


def triples(z,grade):
    assert grade in ('score','exact')
    rows=z['examples']
    x=np.asarray([r[grade] for r in rows],dtype=np.int32)
    free=np.asarray([r['tie'] for r in rows])|np.asarray([r['cap'] for r in rows])
    return np.stack([x,x*(1-free),np.maximum(x,free)],axis=2)


def orient(arr,slot,key,w,k):
    if key in ('SO','RO','R'):
        ids=np.array([INDEX[f'{w}.{k}.{key}{s}'] for s in (0,1)])
        return arr[np.arange(len(slot)),ids[slot]]
    return arr[:,INDEX[w+'.'+('Full' if key=='Full' else f'{k}.Pool')]]


def readouts(arr,slot,w,k):
    physical=arr[:,[INDEX[f'{w}.{k}.{t}'] for t in BAL]]
    y=choose(physical,slot)
    for key in ('SO','RO','R','Pool','Full'):
        y[key]=orient(arr,slot,key,w,k)
    y['opposite']=orient(arr,1-slot,'R',w,k)
    return physical,y


def split_arms(arr,slot,r):
    result={}
    for a in 'BMCO':
        ids=[INDEX[r+'.'+a+('' if a=='B' else str(s))] for s in (0,1)]
        result[a]=arr[np.arange(len(slot)),np.asarray(ids)[slot]]
    return result


def source(arr,slot,prev,grade):
    d={}
    for tag in ('RR','SS','GG'):
        for r in TIMES:
            if tag=='RR':
                m=split_arms(arr,slot,r)
            else:
                m={}
                for a in 'MC':
                    x=prev[r,tag,a]
                    free=x['cap']|x['tie']
                    v=x[grade]
                    m[a]=np.stack([v,v*(1-free),np.maximum(v,free)],axis=1)
            d[tag,r]=minus(m['M'],m['C'])
    out={}
    for t in ('RR','RR-SS','RR-GG'):
        a,b,c=[d['RR',r] if t=='RR' else minus(d['RR',r],d[t[-2:],r]) for r in TIMES]
        out.update({t+'.low':a,t+'.high':c,t+'.change':minus(c,a),
                    t+'.native':b,t+'.native_change':minus(c,b)})
    assert len(out)==15
    return out


def group(v):
    assert len(v) in (744,1488)
    return v.reshape(186,-1,3).sum(1)


def tables(z,hist,grade):
    arr=triples(z,grade)
    slot=np.asarray([r['slot'] for r in z['examples']])
    assert all(all(r[k]==v[k] for k in IDS) for r,v in zip(z['examples'],hist['examples'],strict=True))
    ordinary={};word={};detail={}
    split=source(arr,slot,mx.select(hist),grade)
    for k in WIDTHS:
        _,a=readouts(arr,slot,'A',k)
        physical,b=readouts(arr,slot,'W',k)
        for x,y in PAIRS:ordinary[f'{k}.{x}-{y}']=minus(a[x],a[y])
        cc,report=shared(physical,slot)
        for name,v in cc.items():word[f'{k}.{name}']=v
        word[f'{k}.RR-Full']=minus(b['RR'],b['Full'])
        detail[str(k)]=report
    frames={}
    for family,h in [('ordinary',ordinary),('word',word),('split',split)]:
        assert 2*len(h)==FAMILIES[family][0]
        frames[family]={z['name'][-1]+'.'+key:group(v) for key,v in h.items()}
    return frames,detail


def flags(family,rows):
    positive=lambda k:rows[k].get('sim_lo',0)>0
    negative=lambda k:rows[k].get('sim_hi',0)<0
    out={}
    for reader in '37':
        if family=='split':
            base=reader+'.RR.'
            for t,u in [('low','change'),('native','native_change')]:
                out[base+t]=negative(base+t) and positive(base+'high') and positive(base+u)
            continue
        for k in WIDTHS:
            p=f'{reader}.{k}.'
            for a in (DIRECTED if family=='word' else ('RG','SR')):
                out[p+a+'.three']=all(positive(p+a+'-'+b) for b in [a[0]*2,a[1]*2,a[::-1]])
                if family=='word':
                    for menu in (a,'SGR'):out[p+a+'.above.'+menu]=positive(p+a+'-shared.'+menu)
            if family=='word':
                for menu in MENUS:out[p+menu+'.loss']=positive(p+menu+'.free-shared')
    return out


def assess(h,family,randomize=True):
    p,seed=FAMILIES[family]
    assert len(h)==p and all(v.shape==(186,3) for v in h.values())
    names=list(h)
    mat=np.column_stack([v[:,0] for v in h.values()])/8.
    flat=np.ptp(mat,axis=0)==0
    info=intervals(mat.mean(0),resample(mat,np.random.default_rng(seed)),names)
    info.update(seed=seed,groups=186,requests=1488,descriptive=[k for k,u in zip(names,flat,strict=True) if u])
    if randomize:
        r=flip(mat,names,seed+1)
        r['holm']=holm({k:1. if flat[i] else r['p'][k] for i,k in enumerate(names)})
        for k in info['descriptive']:r['holm'][k]=r['p'][k]=None
        info['sign_flip']=r
    for j,(key,v) in enumerate(h.items()):
        row=info['scores'][key]
        n,lo,hi=map(int,v.sum(0))
        assert lo<=n<=hi and abs(n/1488.-row['est'])<1.e-12
        assert flat[j]==('sim_lo' not in row)
        row.update(net=n,worst=lo,best=hi)
    info['decisions']=flags(family,info['scores'])
    return info


def outcome(v):
    x=v[:,0]
    paired=x.reshape(-1,2)
    disp=x.reshape(-1,2,4)
    return dict(correct=int(x.sum()),with_cue=int(paired[:,0].sum()),without_cue=int(paired[:,1].sum()),
                both=int((paired.sum(axis=1)==2).sum()),neither=int((paired.sum(axis=1)==0).sum()),
                display_grade_change=int((disp[:,0]!=disp[:,1]).sum()),
                worst=int(v[:,1].sum()),best=int(v[:,2].sum()))


def descriptive(z,grade):
    arr=triples(z,grade)
    slot=np.asarray([r['slot'] for r in z['examples']])
    outcomes={};transfer={};per_request={}
    for k in WIDTHS:
        a,b=[readouts(arr,slot,w,k)[1] for w in FORMS]
        for key in DIRECTED:
            for target in (key[0]*2,key[1]*2,key[::-1]):
                left=b[key][:,0];right=b[target][:,0]
                per_request[f'{k}.{key}-{target}']=dict(win=int((left>right).sum()),loss=int((left<right).sum()),
                    both=int((left*right).sum()),neither=int(((1-left)*(1-right)).sum()))
        for tag in a:
            for w,d in zip(FORMS,(a,b),strict=True):
                outcomes[f'{w}.{k}.{tag}']=outcome(d[tag])
            x=a[tag][:,0];y=b[tag][:,0]
            transfer[f'{k}.{tag}']=dict(A_only=int((x>y).sum()),W_only=int((y>x).sum()),
                                        both=int((x*y).sum()),neither=int(((1-x)*(1-y)).sum()))
    for r in TIMES:
        for a,v in split_arms(arr,slot,r).items():outcomes[f'{r}.{a}']=outcome(v)
    return dict(outcomes=outcomes,transfer=transfer,per_request=per_request)


def summary(z):
    hist=z['examples']
    changes={}
    for key in ('repeat','word','native'):
        indices=[i for i,k in enumerate(LINKS) if k.startswith(key+'.')]
        changes[key]=dict(rows=len(hist)*len(indices),**{
            f:sum(r['changes'][f][i] for r in hist for i in indices) for f in DIFF})
    movement={}
    for w in FORMS:
        for j,t in enumerate(('96.RR','384.RR','96.Pool','384.Pool')):
            xs=[v[w][j] for v in z['movement']]
            movement[f'{w}.{t}']=dict(exchanged=sum(xs),unchanged=xs.count(0),maximum=max(xs),pairs=len(xs))
    pools={}
    for j,k in enumerate(WIDTHS*2):
        count=[r['pool'][j] if not r['slot'] else k-r['pool'][j] for r in hist]
        pools[f'{FORMS[j//2]}.{k}']=dict(selected=sum(count),total=len(count)*k,ties=count.count(k//2),
                          favored=sum(n>k//2 for n in count),empty=count.count(0),full=count.count(k))
    misses=[r for r in hist if r['slot']!=r['annotated']]
    new=[INDEX[k] for k in COLS if k not in ('A.Full','A.384.R0','A.384.R1')]
    assert len(new)==84
    return dict(key=z['name'],groups=z['groups'],each=len(hist),pairs=len(z['movement']),
                misses=len(misses),miss_groups=len({r['group'] for r in misses}),
                traces=len(new)*len(hist),duplicates=sum(sum(r['duplicates']) for r in hist),
                flags={f:sum(r[f][i] for r in hist for i in new) for f in ('tie','first','cap')},
                drift=changes,movement=movement,pools=pools,
                same_relevance=sum(q['relevance']==0 for q in z['movement']),
                **{grade:descriptive(z,grade) for grade in ('score','exact')})


def evaluate(folder=None):
    root=DATA if folder is None else folder/'ri'
    data=[read(root/(k+'.json.gz')) for k in KEYS]
    parents=[reconcile(z,folder) for z in data]
    assert all(all(a[k]==b[k] for k in IDS) for a,b in zip(data[0]['examples'],data[1]['examples'],strict=True))
    for a,b in zip(data[0]['movement'],data[1]['movement'],strict=True):
        assert all(a[k]==b[k] for k in ('length','exchange','group','display','cue'))
    reports={}
    for grade in ('score','exact'):
        boxes={k:{} for k in FAMILIES}
        detail={}
        for z,prior in zip(data,parents,strict=True):
            frames,info=tables(z,prior,grade)
            detail[z['name']]=info
            for family,v in frames.items():boxes[family].update(v)
        reports[grade]=dict(menus=detail,**{name:assess(r,name) for name,r in boxes.items()})
    return reports


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,help='root with the ri, mixed and encoding tables')
    p.add_argument('--summary',action='store_true')
    a=p.parse_args()
    if a.summary:
        root=DATA if a.data is None else a.data/'ri'
        out={}
        for k in KEYS:
            z=read(root/(k+'.json.gz'))
            reconcile(z,a.data)
            out[k]=summary(z)
    else:out=evaluate(a.data)
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':main()
