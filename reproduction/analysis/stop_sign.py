"""Replay two strict sign decisions using only revealed grades when choosing the next action."""
from argparse import ArgumentParser
from fractions import Fraction as F
import json
from math import lcm
from pathlib import Path
import numpy as np
from . import selected_log as s,selected_cost as study,check_order as control,transfer_data as d

KEYS=('J','C-Z')
METHODS=(*KEYS,'switch','uniform')
SEEDS={**control.RANDOM,'window':261324,'original':261325}


def example(views,policy,table):
    """Construct an observed file and a hidden answer oracle with aligned, eligible indices."""
    public=[]
    hidden={}
    cursor=0
    for j,view in enumerate(views):
        n=len(view['questions'])
        a=[policy(j,i,q) for i,q in enumerate(view['questions'])]
        assert n and all(type(k) is int and k in (0,1) for k in a)
        g=[table(j,i,q) for i,q in enumerate(view['questions'])]
        assert all(len(r)==2 and all(0<=x<=1 for x in r) for r in g)
        public.append(dict(group=view['group'],pages=2,chosen=a,grades=[r[t] for r,t in zip(g,a,strict=True)]))
        if n<=1:continue
        for row in g:
            for t,v in enumerate(row):hidden[cursor,t]=v
            cursor+=1
    observed=s.prepare(public)
    assert {(x.row,x.slot) for x in observed}==set(hidden)
    return observed,hidden


def extensions(root):
    from . import location_inputs as loc,session_inputs as session,bank_inputs as bank
    views,place,_=loc.read(root)
    gallery,_,record,_=session.read(root)
    fields,groups,_,_=bank.read(root)
    assert views==gallery==groups['window']
    cases={'window':{},'original':{}}
    def large(j,i,q):return q['large']
    for mode in ('3','7'):
        def ranked(j,i,q):
            calls=place[mode][j]['records'][i]['calls']
            return [F(calls[f'r{i}.ratio{t}'][0]) for t in (0,1)]
        cases['window']['location.'+mode]=example(views,large,ranked)
    for menu in ('ratio','one'):
        def suffix(j,i,q):
            return [F(record[j][i]['calls'][menu+str(t)][0]) for t in (0,1)]
        cases['window']['session.'+menu]=example(gallery,large,suffix)
    for label,panel in [('window','window'),('original','double')]:
        rows=fields['rows'][panel]
        def chosen(j,i,q):return d.arrivals.chosen(rows[j][i]['scores'],2)
        def isolated(j,i,q):
            return [d.mean(F(a[0]) for a in rows[j][i]['calls'][key]) for key in ('first','second')]
        cases[label]['bank']=example(groups[panel],chosen,isolated)
    return cases


def fixation(cells,off,truth):
    """An integer ledger, with one reveal per call. No test of a complete-table sign here."""
    base=s.conditional(cells,{})
    def ledger(k):
        lower,upper=[F(base['limits'][k][field]['exact']) for field in ('lower','upper')]
        val=[x.w*x.slope(k) for x in off]
        increase=[v*truth[x.row,x.slot]-min(0,v) for v,x in zip(val,off,strict=True)]
        decrease=[abs(v)-a for v,a in zip(val,increase,strict=True)]
        scale=lcm(*(t.denominator for t in (lower,upper,*increase,*decrease)))
        def scale_up(x):
            y=x*scale
            assert y.denominator==1
            return y.numerator
        assert min(increase+decrease)>=0
        assert lower+sum(increase)==upper-sum(decrease)
        return (scale_up(lower),scale_up(upper),list(map(scale_up,increase)),list(map(scale_up,decrease)))
    return tuple(map(ledger,KEYS))


def closed(lo,hi):
    return lo>0 or hi<=0


def path(orders,method,case):
    """Stop after both signs are resolved. Switch only after the first is known."""
    (a,b,ap,bm),(u,v,up,vm)=case
    if closed(a,b) and closed(u,v):return []
    if method=='switch':
        # The prefix uses J, then uses C−Z if that condition is still unresolved.
        seen=set()
        for i in orders['J']:
            if closed(a,b):break
            seen.add(i)
            a+=ap[i]
            b-=bm[i]
            u+=up[i]
            v-=vm[i]
        sequence=orders['J'][:len(seen)]
        if closed(u,v):return sequence
        remainder=(i for i in orders['C-Z'] if i not in seen)
    else:
        sequence=[]
        remainder=orders[method]
    for i in remainder:
        sequence.append(i)
        a+=ap[i]
        b-=bm[i]
        u+=up[i]
        v-=vm[i]
        if closed(a,b) and closed(u,v):return sequence
    raise AssertionError('unknown sign after observing all grades')


def report(panel,inputs):
    seed=SEEDS[panel]
    placements=control.B
    data={};ranks={};main={}
    for k,(public,hidden) in inputs.items():
        off,ranks[k]=control.schedule(public)
        if data:assert n==len(off)
        n=len(off)
        assert all(x.grade is None for x in off)
        data[k]=fixation(public,off,hidden)
        truth=study.run_terms(public,hidden)
        main[k]=dict(calls=n,selected=len(public)-n,values={a:str(v) for a,v in truth.items()},
                     signs={i:truth[i]>0 for i in KEYS},default={},orders={})
    assert placements==1000
    rng=np.random.Generator(np.random.PCG64(seed))
    allorders=[]
    result={code:{method:[] for method in METHODS} for code in data}
    for draw in range(placements+1):
        ids=rng.permutation(n).tolist() if draw else list(range(n))
        if draw:allorders.append(ids)
        stored={}
        for k,case in data.items():
            # Use one permutation as both a random order and the tie break for every priority.
            token=tuple(tuple(ranks[k][j]) for j in KEYS)
            if token not in stored:
                stored[token]={goal:sorted(ids,key=vec.__getitem__) for goal,vec in ranks[k].items()}
            orders=stored[token]
            for method in METHODS:
                if not draw and method=='uniform':continue
                decision=path(orders,method,case)
                if draw:
                    result[k][method].append(len(decision))
                else:
                    public,hidden=inputs[k]
                    off,_=control.schedule(public)
                    seen={(off[i].row,off[i].slot):hidden[off[i].row,off[i].slot] for i in decision}
                    assert len(seen)==len(decision)
                    check=s.conditional(public,seen)
                    assert check['complete'] and check['positive_signs']==main[k]['signs']
                    if seen:
                        seen.popitem()
                        assert not s.conditional(public,seen)['complete']
                    main[k]['default'][method]=len(decision)
                    main[k]['orders'][method]=control.loghash(decision)
    for k,y in result.items():
        z=main[k]
        z['costs']={method:dict(**control.summary(q),full=q.count(n)) for method,q in y.items()}
        z['paired']={i+' vs '+j:control.contrast(y[i],y[j]) for i in METHODS[:-1] for j in METHODS if i!=j}
        z['checksum']=control.loghash(y)
    return dict(cells=main,draws=placements,seed=seed,permutations=control.loghash(allorders))


def run(which,root=d.arrivals.DATA):
    if not __debug__:raise RuntimeError('enable assertions')
    if which=='extensions':
        return {k:report(k,v) for k,v in extensions(root).items()}
    assert which in study.PANELS
    views=d.loaded(which,root)
    inputs={'.'.join(c):study.inputs(views,c) for c in d.CELLS}
    return {which:report(which,inputs)}


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('which',choices=(*study.PANELS,'extensions'))
    cli.add_argument('--data',type=Path,default=d.arrivals.DATA)
    args=cli.parse_args()
    print(json.dumps(run(args.which,args.data),sort_keys=True,allow_nan=False))
