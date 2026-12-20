"""All 24 frozen contrasts and the linked-wording sensitivity on intact two-order units."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from . import channel_inputs as src,channel_policy as p,channel_replay as replay
from . import channel_controls as reference,arrival_stats as base,session_links

NAMES=tuple(m+'.'+k for m in src.MODELS for k in p.TERMS)
METRICS=base.METRICS


def plan(n):
    rng=np.random.Generator(np.random.PCG64(p.SEED))
    ids=rng.integers(n,size=(10000,n))
    x=np.bincount((ids+n*np.arange(10000)[:,None]).ravel(),minlength=10000*n).reshape(10000,n)
    assert (x.sum(axis=1)==n).all()
    return x


def analyze(cube,links,draws):
    """Re-estimate the original case-weighted mean in samples of intact linked clusters."""
    assert len(NAMES)==24 and cube.shape==(119,24,5)
    assert sorted(k for g in links for k in g)==list(range(119))
    base.p.check(cube)
    weights=np.array(list(map(len,links)))
    totals=np.stack([cube[idx,:,0].sum(0) for idx in links])
    assert draws.shape==(10000,len(links))
    dist=(draws@totals)/(draws@weights)[:,None]
    current=cube.mean(0)
    point=current[:,0]
    se=dist.std(axis=0,ddof=1)
    mask=se>1.e-12
    critical=None
    if mask.any():
        mx=np.max(abs((dist[:,mask]-point[mask])/se[mask]),axis=1)
        critical=float(np.quantile(mx,.95,method='inverted_cdf'))
        assert critical==float(np.partition(mx,9499)[9499])
    scores={}
    for j,key in enumerate(NAMES):
        row=scores[key]=dict(**base.ci.bounds(current[j]),se=float(se[j]),direction='unresolved')
        if mask[j]:
            lo,hi=float(point[j]-critical*se[j]),float(point[j]+critical*se[j])
            row.update(sim_lo=lo,sim_hi=hi,direction='positive' if lo>0 else 'negative' if hi<0 else 'unresolved')
    result=dict(planned=24,applicable=int(mask.sum()),groups=len(links),draws=10000,
                seed=p.SEED,critical=critical,method='inverted_cdf',scores=scores)
    result['decisions']=decide(scores)
    return result


def decide(tab):
    d={}
    for m in src.MODELS:
        def status(k):return tab[m+'.'+k]['direction']
        direction=status('residual')
        action='exceeds' if direction=='positive' else (
            'within' if direction=='negative' and status('D11')=='positive' else 'unresolved')
        d[m]=dict(ceiling=action,sites_larger=status('S-W')=='positive',
                  grouping_fixed=status('D_M')=='positive',
                  short_reversal=(status('D_M')==status('HM-ShortM')=='positive' and status('GM-ShortM')=='negative'))
    d['both_exceed']=all(d[k]['ceiling']=='exceeds' for k in src.MODELS)
    return d


def display(m,g,r,old,cases):
    large,small,words=[tuple(q[k] for q in g['questions']) for k in ('large','small','selector_text')]
    grades=np.array([[base.boxes([t]) for t in a['calls']] for a in r['records']])
    assert grades.shape==(4,9,4,5)
    stats,levels=p.evaluate(large,small,grades)
    other=[p.evaluate(large,small,grades,k)[0] for k in ('G1','G2')]
    # The residual uses an absolute coefficient and need not be linear under general mixtures.
    p.near((other[0][1:,:,0]+other[1][1:,:,0])/2,stats[1:,:,0])
    p.near(levels['H.00'],levels['G.00'])
    p.near(levels['H.11']-levels['G.11'],stats[1,:,0])
    p.near(levels['H.M']-levels['G.M'],stats[8,:,0])
    p.near(levels['H.C']-levels['G.C'],stats[9,:,0])
    p.near(levels['H.B'],levels['G.B'])
    original,cost=reference.controls(m,old,small,large,words,levels)
    rate=reference.cost(g,r,large,small)
    for x,k in [('H.11','H'),('G.11','M'),('H.ShortO','short'),('H.B','base'),('H.00','C')]:
        for v in ('visual','reader_text','selector_text','selector_rows'):p.near(rate[x][v],cost['ratio.'+k][v])
    frozen={tag:replay.summarize(pair,large,small,grades) for tag,pair in cases.items()}
    return np.stack([stats,*other]),levels,original,rate,cost,frozen


def summarize(rows):
    v=np.stack([x[0] for x in rows])
    assert v.shape==(238,3,12,4,5)
    return v.reshape(119,2,3,12,4,5)


def means(rows,index):
    def one(g):
        return {k:float(np.mean([q[index][k][g] for q in rows])) for k in rows[0][index]}
    return {t:one(j) for j,t in enumerate(METRICS)}


def report(root=src.DATA):
    views,records,counters,ordinary=src.read(root)
    tables=replay.assignments(root,views)
    links=session_links.groups(root)
    groups=[[i] for i in range(119)]
    regular,linked=plan(119),plan(len(links))
    arms={}
    arrays=[]
    for m in src.MODELS:
        rows=[display(m,g,z,w,tables[i//2]) for i,(g,z,w) in enumerate(
            zip(views,records[m],ordinary[m],strict=True))]
        arrays.append(summarize(rows))
        arms[m]=dict(levels=means(rows,1),ordinary=means(rows,2),split_cost=reference.aggregate([r[3] for r in rows]),
                     ordinary_cost=reference.aggregate([r[4] for r in rows]),
                     replays=replay.reduce([r[5] for r in rows]))
    values=np.concatenate(arrays,axis=3)
    assert values.shape==(119,2,3,24,4,5)
    families={}
    for j,name in enumerate(METRICS):
        a=values[:,:,:,:,j,:]
        cases=a[:,:,0].mean(1)
        base.p.check(cases)
        split={'order0':a[:,0,0],'order1':a[:,1,0],'mixed1':a[:,:,1].mean(1),'mixed2':a[:,:,2].mean(1)}
        families[name]=dict(original=analyze(cases,groups,regular),linked=analyze(cases,links,linked),
                      by_case={k:cases[:,t,0].tolist() for t,k in enumerate(NAMES)},
                      subgroups={k:{col:base.ci.bounds(r) for col,r in zip(NAMES,v.mean(0),strict=True)}
                                 for k,v in split.items()})
    return dict(cases=119,displays=238,per_reader=952,primary=METRICS[0],orientation=reference.orientation(views),
                archived=replay.EXPECTED,counters=counters,readers=arms,panels=families)


if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=src.DATA)
    print(json.dumps(report(parser.parse_args().data),allow_nan=False))
