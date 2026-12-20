"""Audit the two extra controls using anonymous group timings, answer flags and exact stopping."""
import argparse,gzip,json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from controls.paired_sign import SignAudit
from rerun.programs.audit_order import ORDER
from . import pair_identity as identity
from .rates import ARMS

DATA=Path(__file__).resolve().parents[1]/'data'/'timed'
KEYS=('attrain3','attrain7')
SMOKE=('atsm3','atsm7')
WIDTHS=(96,384)
LANES={'joint':['B','O0','O1'],'audit':['M0','M1','C0','C1']}
OLD=('score','exact','fail','cap','tie','length')
NEW=OLD+('any_tie',)
STATS=('text','value','score','exact','length','cap','tie','fail')
CLOCKS=('features','context','joint','audit','grade','gap','total')


def read(path):
    x=json.loads(gzip.decompress(path.read_bytes()))
    assert path.name==x['name']+'.json.gz'
    return x


def posints(row,keys):
    assert all(type(row[k]) is int and row[k]>0 for k in keys)


def clock(block,previous=None):
    t=block['times']
    posints(t,('features','total','elapsed','setup','grade','peak'))
    assert type(t['resumed']) is int and 0<=t['resumed']<block['step']
    out=Counter({k:t[k] for k in ('features','grade')})
    assert len(block['views'])==2
    for v in block['views']:
        posints(v,('context','audit','joint','total'))
        assert v['total']==v['context']+v['audit']+v['joint']
        for k in ('joint','audit','context'):out[k]+=v[k]
    out['gap']=t['total']-sum(out.values())
    assert out['gap']>=0 and t['elapsed']>=t['total']
    out['total']=t['total']
    if previous:
        assert previous['resumed']<=t['resumed']
        if previous['resumed']==t['resumed']:
            assert t['setup']==previous['setup'] and t['peak']>=previous['peak']
            assert t['elapsed']>=previous['elapsed']+t['total']
        else:assert t['resumed']==block['step']-1
    else:assert block['step']==1 and t['resumed']==0
    return out


def stream(blocks):
    tests=[SignAudit(len(blocks),8,8) for _ in WIDTHS]
    assert all(t.threshold==320 for t in tests)
    first=None
    last=None
    spans=[]
    total=[0,0]
    for step,b in enumerate(blocks,1):
        assert b['step']==step
        spans.append(clock(b,last))
        last=b['times']
        for j,(t,v) in enumerate(zip(tests,b['net'],strict=True)):
            assert type(v) is int and -8<=v<=8
            if t.decision is None:t.observe(v)
            total[j]+=v
        decisions=[None if t.decision is None else asdict(t.decision) for t in tests]
        assert b['decisions']==decisions
        if all(decisions) and first is None:first=step
    assert first==max(t.decision.groups for t in tests)
    endpoints={}
    for k,t,n in zip(WIDTHS,tests,total,strict=True):
        sign=(n>0)-(n<0)
        endpoints[str(k)]=dict(decision=asdict(t.decision),net=n,census=sign,wrong=t.decision.sign!=sign)
    continuous=not last['resumed']
    def charge(n):
        sums={k:sum(s[k] for s in spans[:n]) for k in CLOCKS}
        assert sums['total']==sum(sums[k] for k in CLOCKS[:-1])
        sums['base']=sums['features']+sums['context']+sums['joint']
        assert sums['base']+sums['audit']+sums['grade']+sums['gap']==sums['total']
        if continuous:sums['elapsed']=blocks[n-1]['times']['elapsed']
        return {k:v/1.e9 for k,v in sums.items()}
    a,z=charge(first),charge(len(blocks))
    return dict(endpoints=endpoints,first=first,stop=a,full=z,continuous=continuous,
                setup=last['setup']/1.e9 if continuous else None,
                peak_bytes=max(r['times']['peak'] for r in blocks),
                extra_fraction=a['audit']/z['audit'],extra_over_base=a['audit']/z['base'],
                full_over_base=z['audit']/z['base'],
                elapsed_fraction=a['elapsed']/z['elapsed'] if continuous else None)


def compare(row,ref):
    for label,fields in (('old',OLD),('new',NEW)):
        item=row[label]
        assert sorted(item)==sorted(fields)
        for key in fields:
            assert len(item[key])==14
            if key=='length':
                assert all(type(a) is int and 1<=a<=24 for a in item[key])
            else:assert all(a in (0,1) for a in item[key])
        assert all(not c or n==24 for c,n in zip(item['cap'],item['length'],strict=True))
    old,new=row['old'],row['new']
    assert all(x<=y for x,y in zip(new['tie'],new['any_tie'],strict=True))
    for flag in ('text','value'):
        assert len(row[flag])==14 and all(x in (0,1) for x in row[flag])
    changes={k:row[k] for k in ('text','value')}
    for name in OLD:changes[name]=[int(x!=y) for x,y in zip(new[name],old[name],strict=True)]
    for i in range(14):
        assert changes['value'][i]<=changes['text'][i] and changes['score'][i]<=changes['value'][i]
        assert changes['fail'][i]<=changes['value'][i] and changes['exact'][i]<=changes['text'][i]
    if ref is not None:
        assert [row[k] for k in ('display','prompt','slot','annotated')]==[ref[k] for k in ('display','prompt','slot','annotated')]
        for k in ('score','exact','fail','cap','tie'):
            # Fixed low and the shared high are contiguous sections of the original seven settings.
            assert old[k]==[int(v) for a in (28,21) for v in ref[k][a:a+7]]
    return changes


def grades(blocks,prior):
    totals=Counter()
    mismatch={str(k):{t:Counter() for t in LANES} for k in WIDTHS}
    counts={a:{str(k):Counter() for k in WIDTHS} for a in ('old','new')}
    before=[0,0]
    for b in blocks:
        assert len(b['examples'])==8
        net=[0,0]
        for i,x in enumerate(b['examples']):
            assert (x['display'],x['prompt'])==divmod(i,4)
            f,j=divmod(i,4)
            s=x['slot']
            assert s in (0,1) and x['annotated']==(f^(j//2)^(j%2))
            ref=prior['examples'][b['group']*8+i] if prior else None
            if ref:assert b['group']==ref['group']
            dr=compare(x,ref)
            totals['misses']+=int(s!=x['annotated'])
            totals['answers']+=14
            for flag in NEW:
                if flag!='length':totals[flag]+=sum(x['new'][flag])
            for col in STATS:totals['change_'+col]+=sum(dr[col])
            for pos,k in enumerate(WIDTHS):
                off=7*pos
                for t,arms in LANES.items():
                    for a in arms:
                        p=off+ARMS.index(a)
                        out=mismatch[str(k)][t]
                        out['answers']+=1
                        for col in STATS:out[col]+=dr[col][p]
                for which,accum in (('old',before),('new',net)):
                    q=x[which]['score']
                    for arm in 'BMCO':
                        a='B' if arm=='B' else arm+str(s)
                        counts[which][str(k)][arm]+=q[off+ARMS.index(a)]
                    accum[pos]+=q[off+1+s]-q[off+3+s]
        assert net==b['net']
    for col in STATS:
        assert sum(stats[col] for x in mismatch.values() for stats in x.values())==totals['change_'+col]
    assert totals['answers']==len(blocks)*112
    return dict(totals=totals,changes=mismatch,selected=counts,old_net=before)


def summarize(obj,folder=None,reference=None):
    key=obj['name']
    assert key in SMOKE+KEYS
    dev=key in SMOKE
    n=1 if dev else 186
    assert obj['family']==8 and obj['threshold']==320
    assert obj['lanes']==LANES and tuple(obj['widths'])==WIDTHS
    assert len(obj['blocks'])==n and len(ORDER)==186 and sorted(ORDER)==list(range(186))
    assert [b['group'] for b in obj['blocks']]==([0] if dev else list(ORDER))
    assert obj['origin']=='rk'+key[2:]
    prior=None
    if not dev:
        if reference is None:
            p=(DATA.parent if folder is None else folder)/'receipts'/(obj['origin']+'.json.gz')
            prior=read(p)
            assert identity.verify(prior,folder)==tuple(obj['certificate'])
        else:
            prior,cert=reference
            assert tuple(cert)==tuple(obj['certificate'])
        assert prior['name']==obj['origin'] and prior['rates'][3:5]==['n4','f1']
        assert tuple(prior['columns'])==ARMS
    trace=stream(obj['blocks'])
    scores=grades(obj['blocks'],prior)
    if prior is not None:
        assert scores['totals']['misses']==sum(q['slot']!=q['annotated'] for q in prior['examples'])
    for k,x,y in zip(WIDTHS,scores['old_net'],trace['endpoints'].values(),strict=True):
        a=scores['selected']['old'][str(k)]
        b=scores['selected']['new'][str(k)]
        assert x==a['M']-a['C'] and y['net']==b['M']-b['C']
    if dev:
        direct=obj['development']
        for name in ('path384','path96','wide384','wide96'):
            d=direct[name]
            assert d['comparisons']==24 and .99<d['min_cosine']<1.01
        assert direct['repeated']==168
        return dict(name=key,sanity=True,direct=direct,grades=scores,endpoints=trace['endpoints'])
    assert not obj['development']
    return dict(name=key,groups=n,requests=8*n,grades=scores,**trace)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='*')
    p.add_argument('--graded',type=Path)
    a=p.parse_args()
    for key in a.keys or KEYS:
        if key not in KEYS:raise ValueError(key)
        folder=DATA if a.graded is None else a.graded/DATA.name
        z=read(folder/(key+'.json.gz'))
        print(json.dumps(summarize(z,a.graded),indent=2,sort_keys=True,allow_nan=False))


if __name__=='__main__':main()
