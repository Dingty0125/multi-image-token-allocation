"""Registered receipt experiment. All actions select from the original W calls."""
from collections import Counter
import json
import numpy as np
from . import cue_inputs as a
from .panels import resample,intervals

SEED=261290
RIVALS=('Short.SG','Short.Hard')+a.FIXED
LAWS=a.LAWS
MODES=tuple(x if m=='repeat' else m+'.'+x for m in ('repeat','apply','flip') for x in LAWS)
INDEPENDENT=('P','Q','Short')
METHODS=MODES+INDEPENDENT


def score_vectors(view):
    """Map every recipient to its two orientations under both equally likely suppliers."""
    ids=[(x['cue'],x['negative']) for x in view['rows']]
    partners=a.matching(ids)
    assert partners==view['partners']
    long=[view['cues'][i]['long'] for i,_ in ids]
    short=[view['cues'][i]['short'] for i,_ in ids]
    p=np.array([a.direction(x[0],x[1][1]) for x in zip(long,ids,strict=True)],float)
    s=np.array([a.direction(x[0],x[1][1]) for x in zip(short,ids,strict=True)],float)
    result={'P':p,'Q':1-p,'Short':s}
    for key in MODES:
        rule,law=key.split('.') if '.' in key else ('repeat',key)
        d=np.array([a.second(ids[j],ids[i],long[j],rule) for i,j in enumerate(partners[law])],float)
        result[key]=(p+d)/2
    assert (result['L']==.5).all() and (result['C']+result['T']==p+.5).all()
    distinct=len({p[i] for i,(_,b) in enumerate(ids) if not b})==2
    assert np.array_equal(result['C'],p if distinct else result['L'])
    assert np.array_equal(result['T'],result['L'] if distinct else p)
    for k in ('apply','flip'):
        for law in LAWS:assert np.array_equal(result[k+'.'+law],p if law=='L' else result[law])
    return result


def policies(obj):
    # Each column names exactly one emission within a recipient, including opposite orientations.
    rows=obj['displays']
    choices=[score_vectors(v) for v in rows]
    n=4*len(rows)
    joined={k:np.concatenate([r[k] for r in choices]) for k in METHODS}
    info={}
    own=joined['P']
    err=np.array([r['cue']^r['negative']^v['order'] for v in rows for r in v['rows']])
    counts={}
    for k,x in joined.items():
        counts[k]=dict(away=float(np.abs(x-own).sum()),miss=float(np.abs(x-err).sum()),
                       split=int((x==.5).sum()))
    assert counts['P']['miss']==16 and counts['C']['away']<=16
    info.update(n=n,routing=counts,short_ties=sum(u['short'][0]==u['short'][1] for v in rows for u in v['cues']))
    mat={}
    for menu,start in zip(a.MENUS,(0,2),strict=True):
        for label,v in joined.items():
            x=np.zeros((n,len(a.ACT)))
            x[:,start]=1.-v
            x[:,start+1]=v
            mat[label+'.'+menu]=x
    for k in a.FIXED:
        x=np.zeros((n,len(a.ACT)))
        x[:,a.ACT.index(k)]=1.
        mat[k]=x
    assert all(np.all(v.sum(1)==1) for v in mat.values())
    return mat,info


def family():
    out=[]
    for reader in a.READERS:
        for menu in a.MENUS:
            C,L,P=[k+'.'+menu for k in ('C','L','P')]
            out.extend((reader,x,y) for x,y in [(C,L),(P,L),(C,P)]+[(x,r) for x in [C,L] for r in RIVALS])
        out.extend((reader,k+'.SG',k+'.Hard') for k in ('C','L'))
    assert len(set(out))==len(out)==64
    return out


def name(reader,a0,b):
    return reader+'.'+a0+'-'+b


def bounds(x,y,flag):
    """x already combines coefficients on each emission within a given recipient and reader."""
    assert x.shape==y.shape==flag.shape
    individual=(x*y).sum(1)
    alt=x*flag
    lo=individual+(np.minimum(alt,0)-alt*y).sum(1)
    hi=individual+(np.maximum(alt,0)-alt*y).sum(1)
    assert np.all(lo<=individual) and np.all(individual<=hi) and np.all(-1<=lo) and np.all(hi<=1)
    return individual,dict(lower=float(lo.mean()),upper=float(hi.mean()),exposed=int(np.count_nonzero(alt)))


def decisions(scores):
    out={}
    for m in a.READERS:
        for method in a.MENUS:
            C,L=map(lambda s:s+'.'+method,('C','L'))
            def positive(a0,b):return scores[name(m,a0,b)].get('sim_lo',0)>0
            def negative(a0,b):return scores[name(m,a0,b)].get('sim_hi',0)<0
            good=positive(C,L)
            wins=[r for r in RIVALS if positive(C,r)]
            losses=[r for r in RIVALS if negative(L,r)]
            def best(keys):return good and set(keys)<=set(wins) and bool(set(keys)&set(losses))
            out[m+'.'+method]=dict(pair=good,above=wins,below=losses,
                reversals=[r for r in wins if r in losses and good],all=best(RIVALS),short=best(RIVALS[:2]))
    return out


def cost(obj,m,mat):
    rows=[r for v in obj['displays'] for r in v['rows']]
    generated=np.asarray([r['outputs'][m]['generated'] for r in rows])
    answer=sum(r['reader_text'] for r in rows)
    cue=2*sum(v['cues'][r['cue']]['steps'] for v in obj['displays'] for r in v['rows'])
    windows=len(rows)//2
    levels={}
    for name,x in mat.items():
        action=name.rsplit('.',1)[0]
        multiple=0 if name in a.FIXED else 2 if action in INDEPENDENT else 1
        charge=768+multiple*(48 if action=='Short' else 96)
        assert charge in (768,864,960)
        levels[name]=dict(windows=windows,visual=charge*windows,per_pair=charge,
            prefix=82*windows*multiple,cue=cue*multiple/2,reader=answer,generated=float((x*generated).sum()))
    return levels


def flag_tables(obj,grades,m,mat):
    rows=[r['outputs'][m] for v in obj['displays'] for r in v['rows']]
    y=grades[m]['examples']
    cap,tie=[np.array([v[k] for v in y],bool)[:,a.COLS] for k in ('cap','tie')]
    flag=cap|tie
    result=dict(emissions=int(flag.size),tie=int(tie.sum()),cap=int(cap.sum()),exposed=int(flag.sum()),
                changes={},cost=cost(obj,m,mat))
    for k,menu in enumerate(a.MENUS):
        changes={label:np.asarray([r[label][k] for r in rows]) for label in ('text','amount','sequence')}
        own=mat['P.'+menu][:,2*k+1]
        result['changes'][menu]={}
        for label in METHODS:
            channel=mat[label+'.'+menu][:,2*k+1]
            result['changes'][menu][label]={u:float(np.abs(channel-own)@x) for u,x in changes.items()}
    return flag,result


def estimate(grades,field,mat,flag):
    responses={m:np.array([r[field] for r in v['examples']])[:,a.COLS] for m,v in grades.items()}
    levels={}
    for m,y in responses.items():
        cols={k:(x*y).sum(1) for k,x in mat.items()}
        values={k:float(v.mean()) for k,v in cols.items()}
        for i,menu in enumerate(a.MENUS):
            def col(label):return cols[label+'.'+menu]
            assert np.all(col('P')+col('Q')==2*col('L'))
            assert np.all(col('C')+col('T')==col('P')+col('L'))
            assert abs((col('P')-col('C')).sum())<=16
            values['ceiling.'+menu]=float(y[:,2*i:2*i+2].max(1).mean())
        levels[m]=values
    columns={}
    sensitivity={}
    for m,u,v in family():
        k=name(m,u,v)
        diff,sensitivity[k]=bounds(mat[u]-mat[v],responses[m],flag[m])
        columns[k]=diff.reshape(a.N,8).mean(1)
        assert abs(columns[k].mean()-levels[m][u]+levels[m][v])<1e-12
    x=np.column_stack(list(columns.values()))
    assert x.shape==(186,64)
    boot=resample(x,np.random.default_rng(SEED),10000)
    table=intervals(x.mean(0),boot,list(columns))
    for k,r in table['scores'].items():
        r.update(sensitivity[k])
        assert r['lower']<=r['est']<=r['upper']
    assert table['draws']==10000
    table.update(seed=SEED,levels=levels,decisions=decisions(table['scores']))
    return table


def analyze(obj,grades):
    a.check(obj,grades)
    mat,choices=policies(obj)
    flag={};physical={}
    for m in a.READERS:
        flag[m],physical[m]=flag_tables(obj,grades,m,mat)
    results={f:estimate(grades,f,mat,flag) for f in ('score','exact')}
    return dict(primary='score',groups=a.N,choices=choices,readers=physical,panels=results)


def report(base=a.DATA.parent):
    return analyze(*a.read(base))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    print(json.dumps(report(),indent=2,allow_nan=False))
