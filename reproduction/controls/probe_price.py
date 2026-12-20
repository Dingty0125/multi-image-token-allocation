"""Minimum extra widths needed to anchor a set of missing prefix offsets.

Assumes both source prefixes must be nonempty in every extra query. Each row in
the design is (first length, second length, first multiplier, second multiplier).
Scalars are exact. Grid step L and the target residues are chosen by the user.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
import json

from .curves import Head
from .four_widths import baseline, fast, layout, size


def plan(period,targets,limit=None,weighted=False):
    """Return an optimal design with at most limit queries, if feasible."""
    wanted=frozenset(targets)
    if type(period) is not int or period<2:
        raise ValueError('period must be an integer of at least two')
    if not wanted or any(type(j) is not int or not 0<j<period for j in wanted):
        raise ValueError('targets must be nonempty and contain only nonzero residues')
    if limit is None:
        limit=period-1
    if type(limit) is not int or limit<len(wanted):
        raise ValueError('one scalar per target is a lower bound')
    if type(weighted) is not bool:
        raise ValueError('weighted must be a boolean')

    def build(nodes):
        a,b=nodes[0],nodes[-1]
        probes=[]
        if weighted:
            probes.append((a,period-b,2,1))
        elif a+b<=period:
            probes.append((a,period,1,1))
        else:
            probes.append((period,period-b,1,1))
        if a!=b:
            probes.append((a,period-b,1,1))
        for v in nodes[1:-1]:
            x,y=(a,v) if v-a>=b-v else (v,b)
            probes.append((x,period-y,1,1))
        total=sum(i+k for i,k,_,_ in probes)
        price=sum(period-max(v-a,b-v) for v in nodes)
        if not weighted:
            price+=min(b,period-a)
        assert total==price and len(probes)==len(nodes)
        assert all(1<=i<=period and 1<=k<=period for i,k,_,_ in probes)
        return dict(positions=total,vertices=nodes,probes=probes)

    sets={tuple(sorted(wanted.union(extra))) for extra in
          ((),(1,),(period-1,),(1,period-1))}
    options=(build(nodes) for nodes in sets if len(nodes)<=limit)
    return min(options,key=lambda x:(x['positions'],len(x['vertices']),x['vertices']))


class Equations:
    """Sparse rational elimination of measured scalar rows on a prefix fit."""
    def __init__(self,fit,measurements):
        self.fit=fit
        self.basis={}
        for params,output in measurements:
            rest,coef=self.reduce(params)
            if not coef:
                if rest!=output:
                    raise ValueError('inconsistent measurements')
                continue
            pivot=min(coef)
            scale=coef.pop(pivot)
            # pivot variable = offset + sum of remaining variables times weights
            self.basis[pivot]=((F(output)-rest)/scale,{j:-v/scale for j,v in coef.items()})

    def reduce(self,params):
        const,coef=self.fit.output(*params)
        while coef.keys() & self.basis.keys():
            pivot=min(coef.keys() & self.basis.keys())
            offset,terms=self.basis[pivot]
            a=coef.pop(pivot)
            const+=a*offset
            for j,b in terms.items():
                coef[j]=coef.get(j,F(0))+a*b
                if not coef[j]:
                    del coef[j]
        return const,coef

    def value(self,params):
        const,coef=self.reduce(params)
        if coef:
            raise ValueError('not enough information for this output')
        return const


def exact_trial(h,limits=(4,5,6)):
    """Recover all eight crossed outputs in a nonuniform head with a text term."""
    n=size(h)
    head=Head([2+i%5 for i in range(n)],[1+i%7 for i in range(n)],11,-3)
    x=tuple(F((i*7)%13-6,i+2) for i in range(n))
    y=tuple(F((i*3)%17-8,i+3) for i in range(n))
    measured=fast(head,(x,y))
    observations=[(i,k,measured(i,k)) for i,k in baseline(h)]
    fit=head.fit(observations)
    assert fit.free==8*h-1
    wanted=[layout(h,j)[u] for j in range(1,5) for u in ('M','C')]
    truth=[head.forward((x,y),*row) for row in wanted]
    result=[]
    for limit in limits:
        for weighted in (False,True):
            ans=plan(8*h,[i*h for i in range(4,8)],limit,weighted)
            queries=ans['probes']
            records=[(row,measured(*row)) for row in queries]
            recovered=Equations(fit,records)
            assert len(recovered.basis)==len(queries)
            assert [recovered.value(row) for row in wanted]==truth
            # The chosen design breaks if any one observation is withheld.
            for i in range(len(records)):
                partial=Equations(fit,records[:i]+records[i+1:])
                assert any(partial.reduce(row)[1] for row in wanted)
            result.append(dict(limit=limit,weighted=weighted,**ans,checked=len(wanted)))
    return dict(h=h,period=8*h,initial=len(observations),known_extra_mass=11,
                known_extra_numerator=-3,designs=result)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions to verify the designs')
    p=ArgumentParser(description=__doc__)
    p.add_argument('--step',type=int,default=12)
    args=p.parse_args()
    print(json.dumps(exact_trial(args.step),indent=2))

