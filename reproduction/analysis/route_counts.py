"""Per-gallery allocation counts and the transfer of a uniformly borrowed slot."""
from argparse import ArgumentParser
from fractions import Fraction as F
from math import lcm
from pathlib import Path
import json
from . import transfer_data as d

PANELS=('double','triple')


def counts(row,m):
    return tuple(row.count(t) for t in range(m))


def moves(a,b):
    assert len(a)==len(b) and sum(a)==sum(b)
    return sum(max(0,u-v) for u,v in zip(a,b,strict=True))


def assignments(grade):
    """For every vector of counts, a cheapest and a most valuable assignment."""
    m=len(grade[0])
    scale=lcm(*(v.denominator for g in grade for v in g))
    zero=(0,)*m
    states={zero:((0,()),(0,()))}
    for g in grade:
        after={}
        for t,val in enumerate(g):
            credit=val*scale
            assert credit.denominator==1
            for h,points in states.items():
                key=(*h[:t],h[t]+1,*h[t+1:])
                cand=tuple((x+credit.numerator,r+(t,)) for x,r in points)
                if key not in after:after[key]=cand
                else:
                    lo,hi=after[key]
                    after[key]=min(lo,cand[0]),max(hi,cand[1])
        states=after
    return {k:tuple((F(x,scale),a) for x,a in pts) for k,pts in states.items()}


def evaluate(grade,r):
    """Direct scores, computed independently of the histogram identity."""
    n=len(r)
    c=sum(g[j] for g,j in zip(grade,r,strict=True))
    o=sum(g[t] for i,g in enumerate(grade) for j,t in enumerate(r) if i!=j)/(n-1)
    z=sum(map(sum,grade),F(0))/len(grade[0])
    return c,o,z


def local(w,grade,chosen):
    n=len(grade)
    assert n==len(chosen)>=2 and all(len(g)==len(grade[0]) for g in grade)
    m=len(grade[0])
    hist=counts(chosen,m)
    base,other,z=evaluate(grade,chosen)
    mu=list(map(sum,zip(*grade,strict=True)))
    fixed=None
    menus={name:{} for name in ('J','Jfix')}
    cases=assignments(grade)
    for h,((low,small),(high,large)) in cases.items():
        dist=moves(h,hist)
        mass=sum(a*b for a,b in zip(h,mu,strict=True))
        lo=(mass-high)/(n-1)
        hi=(mass-low)/(n-1)
        if not dist:
            assert h==hist and fixed is None
            assert low<=base<=high and lo<=other<=hi
            assert (n-1)*other==mass-base
            assert evaluate(grade,small)==(low,hi,z) and evaluate(grade,large)==(high,lo,z)
            fixed={k:x*w for k,x in dict(Cmin=low,Cmax=high,Omin=lo,Omax=hi,Z=z,C=base,O=other,
                   J=2*other-base-z,Jmin=2*lo-high-z,Jmax=2*hi-low-z,
                   Jfix_min=2*lo-base-z,Jfix_max=2*hi-base-z).items()}
        for label,self_score in [('J',high),('Jfix',base)]:
            trial=w*(2*lo-self_score-z),large
            a=menus[label]
            if dist not in a or trial<a[dist]:a[dist]=trial
    for label,menu in menus.items():
        assert set(menu)==set(range(max(menu)+1))
        for cost,(y,r) in menu.items():
            c,o,u=evaluate(grade,r)
            assert cost==moves(hist,counts(r,m)) and u==z
            assert w*(2*o-(c if label=='J' else base)-z)==y
    return fixed,menus


def budget(menus):
    """Exact min-plus convolution and an attaining deterministic assignment at first failure."""
    scale=lcm(*(x.denominator for g in menus for x,r in g.values()))
    frontier=[0]
    path=[]
    for g in menus:
        n=len(frontier)+max(g)
        tmp=[None]*n
        back=[None]*n
        for cost,(y,r) in sorted(g.items()):
            a=y*scale
            assert a.denominator==1
            for j,x in enumerate(frontier,cost):
                total=x+a.numerator
                if tmp[j] is None or total<tmp[j]:
                    tmp[j]=total
                    back[j]=cost
        assert None not in tmp and None not in back
        frontier=tmp
        path.append(back)
    crossing=next((i for i,v in enumerate(frontier) if v<=0),None)
    j=crossing if crossing is not None else frontier.index(min(frontier))
    at=j
    witness=[]
    value=F(0)
    for choice,actions in reversed(list(zip(path,menus,strict=True))):
        delta=choice[j]
        v,r=actions[delta]
        j-=delta
        witness.append(list(r))
        value+=v
    assert j==0 and value==F(frontier[at],scale)
    return dict(moves=crossing,example_cost=at,example_value=str(value),policy=witness[::-1],
                curve=[str(F(v,scale)) for v in frontier])


def cell(views,pair):
    items=d.weights(views)
    exact=[]
    totals={}
    for w,v in items:
        h,actions=local(w,d.answer(v,pair,'default.score'),v['chosen'])
        for k,x in h.items():totals[k]=totals.get(k,F(0))+x
        exact.append(actions)
    out={key:budget([g[key] for g in exact]) for key in ('J','Jfix')}
    assert F(out['J']['curve'][0])==totals['Jmin']
    assert F(out['Jfix']['curve'][0])==totals['Jfix_min']
    assert totals['Jmin']<=totals['J']<=totals['Jmax']
    assert totals['Cmax']>=totals['C']>totals['Z']
    assert totals['Jfix_min']>=totals['Jmin']
    return dict(fixed={k:str(v) for k,v in totals.items()},**out)


def report(panel,root=d.arrivals.DATA):
    if not __debug__:raise RuntimeError('enable assertions')
    assert panel in PANELS
    g=d.loaded(panel,root)
    v=d.weights(g)
    return dict(panel=panel,requests=sum(len(a['chosen']) for _,a in v),galleries=len(v),
                results={'.'.join(pair):cell(g,pair) for pair in d.CELLS})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('panel',choices=PANELS)
    cli.add_argument('--data',type=Path,default=d.arrivals.DATA)
    args=cli.parse_args()
    print(json.dumps(report(args.panel,args.data),sort_keys=True,allow_nan=False))
