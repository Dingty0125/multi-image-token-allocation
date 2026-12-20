"""Question localization and transfer under fixed physical page mappings."""
import argparse,math,json
from collections import Counter,defaultdict
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from . import transfer_data as data, transfer_frontier as chain

PANELS=('long','external')
PRIMARY=('MP.C-Z','External.C-Z','MP.J','External.-J')
SAMPLES=10000
SEED=261318
FILE='physical.json.gz'
MAIN=('C','O','Z','J','C-Z','O-Z','C-O','first','O-first','plurality','agree','first_choice',
      'pages','tokens','coverage','valid_agreement','missed','recovered','top_tie')


def read(root=data.DATA):
    obj=data.arrivals.known.pages.link.read(root/FILE)
    validate(obj)
    return obj


def valid_key(y,m):
    return type(y) is int and 0<=y<m


def validate(obj):
    assert set(obj)=={'denominators','omit',*PANELS}
    den=obj['denominators']
    assert len(den)==396 and min(den)>=1 and sum(den)==2178
    assert obj['omit']==sorted(set(obj['omit'])) and len(obj['omit'])==11
    assert all(valid_key(i,len(den)) for i in obj['omit'])
    for k in PANELS:
        v=obj[k]
        assert [r['file'] for r in v]==sorted(set(r['file'] for r in v))
        assert sum(len(e['pixel']) for e in v)==(4284 if k=='long' else 5562)
        assert sum(len(e['targets'])*len(e['pixel']) for e in v)==(19213 if k=='long' else 23459)
        sizes=Counter()
        text=set()
        for e in v:
            m=len(e['pixel'])
            n=len(e['targets'])
            assert n==len(e['length'])==len(e['scores'])==len(set(e['text']))==len(e['text'])>=2
            assert all(type(x) is int and x>=0 for x in e['text']+e['pixel'])
            assert all(type(x) is int and 1<=x<=76 for x in e['length'])
            assert all(len(s)==m and all(math.isfinite(x) and x<=1e-6 for x in s) for s in e['scores'])
            text.update(e['text'])
            sizes[e['unit']]+=n
            if k=='long':
                assert 4<=m<=20 and valid_key(e['unit'],len(den))
                assert all(z and all(valid_key(i,m) for i in z) for z in e['targets'])
                assert sizes[e['unit']]<=den[e['unit']]
            else:
                assert 9<=m<=468 and e['unit']==e['file']
                assert all(len(set(t))==1 and min(t)>=0 and all(type(i) is int for i in t) for t in e['targets'])
                assert type(e['issue']) is type(e['anomaly']) is bool
        assert (len(v),sum(sizes.values()),len(sizes),len(text))==(
            (398,1918,341,1815) if k=='long' else (121,475,121,475))
    assert sum(r['issue'] for r in obj['external'])==20
    assert sum(r['anomaly'] for r in obj['external'])==5
    assert [(r['unit'],r['content']) for r in obj['external'] if r['unit']!=r['content']]==[(76,72),(98,96)]
    assert [(sum(i<o or i>=len(r['pixel'])+o for r in obj['external'] for z in r['targets'] for i in z),
             sum(invalid(r,o) for r in obj['external'])) for o in (1,0)]==[(5,4),(12,11)]


def invalid(e,offset):
    return any(not valid_key(y-offset,len(e['pixel'])) for z in e['targets'] for y in z)


def payable(e,offset):
    m=len(e['pixel'])
    return [tuple(F(z.count(i+offset),len(z)) for i in range(m)) for z in e['targets']]


def choice(scores):
    return max(range(len(scores)),key=scores.__getitem__)


def outcomes(e,offset):
    """Recipient-side calculation. Denominators exclude the current question from its donor pool."""
    payoff=payable(e,offset)
    n=len(payoff);m=len(payoff[0])
    assert n>=2
    picks=[choice(s) for s in e['scores']]
    freq=Counter(picks)
    totals=list(map(sum,zip(*payoff,strict=True)))
    out=[]
    for i,t in enumerate(picks):
        z=payoff[i]
        counts=freq.copy()
        counts[t]-=1
        other=max(range(m),key=counts.__getitem__)
        c=z[t]
        o=sum(cnt*z[r] for r,cnt in counts.items())/(n-1)
        u=sum(z)/m
        # The supplier-side agreement identity below uses zero vectors for invalid labels.
        a=sum(x*(y-x) for x,y in zip(z,totals,strict=True))/(n-1)
        same=c*(totals[t]-c)/(n-1)
        miss=a-same
        extra=(1-c)*(totals[t]-c)/(n-1)
        assert 0<=miss<=a and 0<=extra<=1-c
        s=e['scores'][i]
        out.append(dict(zip(MAIN,(c,o,u,2*o-c-u,c-u,o-u,c-o,z[0],o-z[0],z[other],
                       F(counts[t],n-1),int(t==0),m,e['length'][i],sum(z),a,miss,extra,
                       int(s.count(s[t])>1)),strict=True)))
    assert sum(v['O'] for v in out)==sum(v['valid_agreement']-v['missed']+v['recovered'] for v in out)
    return out


def combine(items):
    """Pool separate file keys containing the same bytes before computing donor decisions."""
    bins=defaultdict(list)
    for e in items:bins[e['content']].append(e)
    result=[]
    for key,group in bins.items():
        e=group[0].copy()
        assert all(r['pixel']==e['pixel'] for r in group)
        for k in ('text','length','targets','scores'):e[k]=sum((r[k] for r in group),[])
        assert len(set(e['text']))==len(e['text'])
        result.append(e)
    return result


def units(obj,panel,wider):
    items=obj[panel]
    links=list(range(396)) if panel=='long' else [e['content'] for e in items]
    def at(e):return e['unit'] if panel=='long' else e['content']
    parent={x:x for x in links}
    def root(x):
        while x!=parent[x]:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    if wider:
        seen={}
        for e in items:
            for k in ('pixel','text'):
                for t in e[k]:
                    y=seen.setdefault((k,t),at(e))
                    parent[root(at(e))]=root(y)
    ids={}
    for k in links:ids.setdefault(root(k),len(ids))
    result=[ids[root(at(e))] for e in items]
    return len(ids),result


def weight(obj,k,e,equal):
    return F(1,len(e['targets']) if k=='external' or equal else obj['denominators'][e['unit']])


def variants(obj,k):
    rows=obj[k]
    if k=='long':
        yield 'main',rows,0,False
        yield 'equal_display',rows,0,True
        yield 'drop_repeated', [e for e in rows if e['unit'] not in obj['omit']],0,False
    else:
        yield 'main',rows,1,False
        yield 'omit_mismatch',[e for e in rows if e['unit']!=98],1,False
        yield 'pool_content',combine(rows),1,False
        yield 'drop_issue',[e for e in rows if not e['issue']],1,False
        yield 'drop_anomaly',[e for e in rows if not e['anomaly']],1,False
        yield 'drop_invalid',[e for e in rows if not invalid(e,1)],1,False
        yield 'zero_index',rows,0,False
        yield 'zero_valid',[e for e in rows if not invalid(e,0)],0,False
        yield 'omit_all',[e for e in rows if not (e['unit']==98 or e['issue'] or e['anomaly'] or invalid(e,1))],1,False

def aggregate(obj,k,items,offset,equal):
    records=[];n=0;totals=Counter()
    for e in items:
        w=weight(obj,k,e,equal)
        y=outcomes(e,offset)
        total=[sum((d[tag] for d in y),F(0))*w for tag in MAIN]
        totals.update(dict(zip(MAIN,total,strict=True)))
        records.append((total,w*len(y)))
        n+=len(y)
    mass=sum(w for v,w in records)
    point={nm:totals[nm]/mass for nm in MAIN}
    assert point['valid_agreement']-point['missed']+point['recovered']==point['O']
    result=dict(requests=n,displays=len(items),active=len({e['unit'] for e in items}),
                mass=str(mass),offset=offset,point={nm:float(x) for nm,x in point.items()},
                exact={nm:str(x) for nm,x in point.items()})
    return result,records


def chain_bounds(obj,k,point):
    rows=obj[k];z=1 if k=='external' else 0
    mass=sum(weight(obj,k,e,False)*len(e['targets']) for e in rows)
    costs=[];picks=[]
    for e in rows:
        g=payable(e,z)
        costs.extend(data.columns(g,weight(obj,k,e,False)/mass,False))
        picks.extend(choice(s) for s in e['scores'])
    c,o,u,b=data.evaluate(costs,picks)
    j=2*o-c-u
    assert not b and (c,o,u,j)==tuple(F(point[q]) for q in ('C','O','Z','J'))
    result={}
    for term,v in [('O',o),('J',j),('J0',2*o-c)]:
        pairs=[[(r[0],r[1] if term=='O' else data.transform(r,term)) for r in s] for s in costs]
        t=chain.envelope(pairs,{'observed':c,'80':F(4,5)})
        for cond in ('exact','floor'):
            left,right=[F(t[q]['limits']['observed'][cond]['value_exact']) for q in ('lower','upper')]
            assert left<=v<=right
        result[term]=t
    return result


def matrix(obj,panel,records,wider):
    n,idx=units(obj,panel,wider)
    if not wider:assert n==(396 if panel=='long' else 119)
    g=np.zeros((n,3))
    for i,(v,w) in zip(idx,records,strict=True):
        g[i]+=np.asarray((v[MAIN.index('C-Z')],v[MAIN.index('J')]*(1 if panel=='long' else -1),w),float)
    assert np.isfinite(g).all() and g[:,2].sum()>0
    return g


def sample(rng,x,b):
    t=rng.integers(len(x),size=(b,len(x)))
    # Count each cluster as often as drawn, then renormalize by its full retained mass.
    y=np.zeros((b,3))
    for j in range(0,b,128):
        y[j:j+128]=x[t[j:j+128]].sum(axis=1)
    assert (y[:,2]>0).all()
    return y[:,:2]/y[:,2:]


def simultaneous(obs,draws):
    assert draws.ndim==2 and draws.shape[1]==len(obs)
    se=draws.std(axis=0,ddof=1)
    if not np.isfinite(se).all() or se.min()<=0 or (np.ptp(draws,axis=0)==0).any():
        return dict(valid=False,supported=False)
    m=np.max(np.abs((draws-obs)/se),axis=1)
    critical=float(np.quantile(m,.95,method='inverted_cdf'))
    assert critical==sorted(m)[math.ceil(.95*len(m))-1]
    lo=obs-critical*se;hi=obs+critical*se
    return dict(valid=True,critical=critical,supported=bool(np.all(lo>0)),
                interval={name:dict(value=float(v),se=float(s),low=float(a),high=float(b))
                          for name,v,s,a,b in zip(PRIMARY,obs,se,lo,hi,strict=True)})


def boot(obj,records,points,wider):
    rng=np.random.Generator(np.random.PCG64(SEED))
    mat=[matrix(obj,k,records[k],wider) for k in PANELS]
    x,y=[sample(rng,a,SAMPLES) for a in mat]
    draws=np.column_stack([x[:,0],y[:,0],x[:,1],y[:,1]])
    mp,ex=[points[k]['main']['point'] for k in PANELS]
    obs=np.array([mp['C-Z'],ex['C-Z'],mp['J'],-ex['J']])
    for j,a in enumerate(mat):
        assert np.max(abs(a[:,:2].sum(axis=0)/a[:,2].sum()-obs[[j,2+j]]))<1.e-12
    return dict(**simultaneous(obs,draws),seed=SEED,replicates=SAMPLES,
                groups=[len(x) for x in mat],active=[int(np.sum(x[:,2]>0)) for x in mat])


def examine(obj):
    validate(obj)
    results={};records={};frontier={}
    for k in PANELS:
        out={}
        for label,items,offset,equal in variants(obj,k):
            out[label],stats=aggregate(obj,k,items,offset,equal)
            if label=='main':
                records[k]=stats
                frontier[k]=chain_bounds(obj,k,out[label]['exact'])
        results[k]=out
    return dict(main=boot(obj,records,results,False),sensitivity=boot(obj,records,results,True),
                panels=results,bounds=frontier)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=data.DATA)
    a=p.parse_args()
    print(json.dumps(examine(read(a.data)),indent=2,allow_nan=False))
