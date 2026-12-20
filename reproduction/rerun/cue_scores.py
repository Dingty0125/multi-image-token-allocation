"""Recheck the two-candidate cue likelihoods before pairing with any answer scores."""
import argparse,math
from pathlib import Path
from collections import Counter
from .score import digest,read,item,plan,checked,inventory,request,parse
from polar_design3 import pick
from mp_design import ranking

JOBS=('cpsm3','cptrain3')


def inspect(z,k,n,dev):
    ll=z['ll']
    assert ll['steps']==n and ll['extra_text']==2*(41+n) and ll['prefix']==41
    assert ll['aligned'] and ll['visual']==2*k and n>0
    assert len(ll['scores'])==len(ll['logp'])==2
    for row,v in zip(ll['logp'],ll['scores'],strict=True):
        assert len(row)==n and all(math.isfinite(x) and x<=1e-6 for x in row)
        assert math.isclose(math.fsum(row)/n,v,rel_tol=5e-6,abs_tol=6e-6)
    assert ll['rank']==ranking(ll['scores'])
    choices=z['choices']
    assert choices==[pick(ll['scores'],i) for i in (0,1)]
    assert choices==[int(ll['scores'][1]>ll['scores'][0]),int(ll['scores'][1]<ll['scores'][0])]
    assert ('proof' in z)==dev==('first_cos' in ll)
    if dev:
        proof=z['proof']
        assert ll['first_cos']>.999 and proof['slot']==choices[0]
        assert proof['length']==41+k+n and proof['prefix']==41+k
        assert all(len(bytes.fromhex(proof[r]))==32 for r in ('pos','hidden'))
        err=max(abs(x-y) for x,y in zip(ll['scores'],proof['scores'],strict=True))
        assert 0<=err==proof['delta']<.002 and 0<=proof['max_token']<.002
        assert choices==[pick(proof['scores'],i) for i in (0,1)]
    return ll


def generate(root,key):
    assert key in JOBS
    dev=key=='cpsm3'
    for job in plan([key]):checked(job,root)
    spec=read(root/key/'spec.json')
    parent='rksm3' if dev else 'rktrain3'
    samples,stats,index=inventory(root,'cord','dev' if dev else 'train')
    assert spec['index']==index and spec['stats']==stats and spec['source']==parent
    assert all(pick([v,v],neg)==0 for v in (0.,-1.) for neg in (0,1))
    if dev:samples=samples[:1]
    assert len(samples)==spec['blocks']==(1 if dev else 186)
    common=None
    elapsed=0.
    records=[]
    counts=Counter()
    quality=[]
    targets={}
    for i,(uid,rows) in enumerate(samples):
        f=item(root,parent,i)
        before=read(f)
        z=read(item(root,key,i))
        assert z['key']==before['key']==uid and z['anchor']==digest(f) and z['value']==before['value']
        assert z['seconds']>0 and math.isfinite(z['seconds'])
        elapsed+=z['seconds']
        assert len(before['orders'])==len(z['orders'])==len(z['value'])==2
        names={}
        for j in range(4):
            name,neg=parse(request('cord',rows,*divmod(j,2)))[1:]
            assert neg==bool(j%2)
            if j%2==0:assert name not in names
            assert names.setdefault(name,j//2)==j//2
        assert len(names)==2
        for order,(old,now) in enumerate(zip(before['orders'],z['orders'],strict=True)):
            assert now['flip']==old['flip']==order
            if common is None:common=now['prefix']
            assert now['prefix']==common and len(common)==42 and all(type(x) is int for x in common)
            weights=before['weights'][::1-2*order]
            assert len(weights)==2 and all(len(v)==384 for v in weights)
            assert set(now['masks'])=={'24','48'}
            assert now['masks']['48']==old['preview']
            for k in (24,48):
                bank=now['masks'][str(k)]
                assert len(bank)==2
                for slot,(a,ids) in enumerate(zip(weights,bank,strict=True)):
                    assert ids==sorted(slot*384+h for h in sorted(range(384),key=lambda j:(-a[j],j))[:k])
            assert now['records'].keys()==names.keys()==old['signals'].keys()
            for cue,slot in names.items():
                row=now['records'][cue]
                assert targets.setdefault(cue,row['target'])==row['target']
                assert all(type(x) is int for x in row['target'])
                assert row['48']['ll']==old['signals'][cue]['ll']
                for k in (48,24):
                    record=row[str(k)]
                    ll=inspect(record,k,len(row['target']),dev)
                    counts['calls']+=1
                    counts['visual']+=ll['visual']
                    counts['text']+=ll['extra_text']
                    counts['ties_'+str(k)]+=int(ll['scores'][0]==ll['scores'][1])
                    if dev:
                        counts['reverse']+=1
                        quality.append(dict(width=k,order=order,index=slot,first_cos=ll['first_cos'],**record['proof']))
                    if order:
                        rev=z['orders'][0]['records'][cue][str(k)]['ll']
                        assert ll['scores']==rev['scores'][::-1] and ll['logp']==rev['logp'][::-1]
                records.append(dict(group=i,order=order,cue=slot,long=row['48']['ll']['scores'],
                                    short=row['24']['ll']['scores'],steps=len(row['target'])))
    assert len(records)==4*spec['blocks'] and counts['calls']==2*len(records)
    assert counts['visual']==144*len(records) and not counts['ties_48']
    return records,dict(key=key,blocks=len(samples),seconds=elapsed,per_cue=elapsed/len(records),
                        counts=dict(counts),controls=quality,spec=digest(root/key/'spec.json'))


def gate(z):
    assert z['key']=='cpsm3' and len(z['controls'])==z['counts']['reverse']==z['counts']['calls']==8
    assert 0<z['per_cue']<=3.6
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('key',choices=JOBS)
    a=p.parse_args()
    _,z=generate(a.work,a.key)
    if a.key==JOBS[0]:gate(z)
    print(a.key,z['blocks'],z['counts'])
