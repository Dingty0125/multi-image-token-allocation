"""Small-graph audit of the probe price, independent of the extremal-set formula.

Enumerate all feasible edge multisets from raw positive lengths up to L.
Larger lengths reduce modulo L to 1 through L without increasing cost.
For the weighted lower bound optimistically mark every cyclic component as fixed.
Any component missed by this relaxation is a tree with no empty-prefix anchor,
so a free root offset propagates throughout it for every positive multiplier.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations,combinations_with_replacement
import json


def relax(period,edges):
    # Compute root reachability and count cycles with a disjoint set.
    nodes=list(range(period))
    cycles=[0]*period
    for a,b in edges:
        u,v=nodes[a],nodes[b]
        if u==v:
            cycles[u]+=1
        else:
            nodes=[u if x==v else x for x in nodes]
            cycles[u]+=cycles[v]
    plain=rich=0
    for i,component in enumerate(nodes[1:]):
        if component==nodes[0]:
            plain|=1<<i
        elif cycles[component]:
            rich|=1<<i
    return plain,plain|rich


def lower(period):
    if type(period) is not int or period<2:
        raise ValueError('invalid period')
    weights=Counter()
    for i in range(1,period+1):
        for k in range(1,period+1):
            endpoints=tuple(sorted((i%period,(-k)%period)))
            if endpoints==(0,0):
                continue
            if endpoints not in weights or weights[endpoints]>i+k:
                weights[endpoints]=i+k
    full=1<<(period-1)
    inf=period*period*3
    best=[[[inf]*full for _ in range(period)] for _ in range(2)]
    tested=0
    for q in range(1,period):
        for edges in combinations_with_replacement(weights,q):
            tested+=1
            cost=sum(weights[e] for e in edges)
            for group,mask in enumerate(relax(period,edges)):
                tab=best[group][q]
                tab[mask]=min(tab[mask],cost)
        for group in range(2):
            tab=best[group][q]
            for mask in reversed(range(1,full)):
                tab[mask]=min(tab[mask],best[group][q-1][mask])
                for i in range(period-1):
                    if mask&(1<<i):
                        sub=mask^(1<<i)
                        tab[sub]=min(tab[sub],tab[mask])
    return best,tested


def check(period):
    from .probe_price import plan
    best,tested=lower(period)
    verified=0
    for n in range(1,period):
        for targets in combinations(range(1,period),n):
            index=sum(1<<(j-1) for j in targets)
            for limit in range(n,period):
                for group in (0,1):
                    proposal=plan(period,targets,limit,weighted=bool(group))
                    cost=best[group][limit][index]
                    assert proposal['positions']==cost,(period,targets,limit,group,cost,proposal)
                    verified+=1
    return dict(period=period,multisets=tested,comparisons=verified)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions to run the checks')
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--through',type=int,choices=range(2,8),default=6)
    args=parser.parse_args()
    print(json.dumps([check(i) for i in range(2,args.through+1)],indent=2))

