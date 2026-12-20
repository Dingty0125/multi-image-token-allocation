"""Exact lower bounds under per-display assignment counts and unobserved grades. No dependencies."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm
from pathlib import Path
import json
from . import selected_log as log

GOALS=('C-Z','J')
METHODS=('envelope','original','weight')


def assignment(cost):
    """Minimum one-to-one assignment on integer costs. Verify feasible dual prices and equality."""
    n=len(cost)
    if n<1 or any(len(x)!=n for x in cost):raise ValueError('expected square costs')
    left=[0]*(n+1)
    right=[0]*(n+1)
    paired=[0]*(n+1)
    for i in range(1,n+1):
        # Grow the set of tight edges starting at a new row.
        paired[0]=i
        at=0
        slack=[None]*(n+1)
        parent=[None]*(n+1)
        used=[False]*(n+1)
        while paired[at]:
            used[at]=True
            source=paired[at]
            next_col=None
            for j in range(1,n+1):
                if used[j]:continue
                q=cost[source-1][j-1]-left[source]-right[j]
                if slack[j] is None or q<slack[j]:
                    slack[j]=q
                    parent[j]=at
                if next_col is None or slack[j]<slack[next_col]:next_col=j
            delta=slack[next_col]
            for j in range(n+1):
                if used[j]:
                    left[paired[j]]+=delta
                    right[j]-=delta
                else:slack[j]-=delta
            at=next_col
        while at:
            paired[at]=paired[parent[at]]
            at=parent[at]
    assert sorted(paired[1:])==list(range(1,n+1))
    answer=[None]*n
    for j,r in enumerate(paired[1:]):answer[r-1]=j
    total=sum(row[t] for row,t in zip(cost,answer,strict=True))
    assert all(left[i+1]+right[j+1]<=q for i,row in enumerate(cost) for j,q in enumerate(row))
    assert total==sum(left[1:])+sum(right[1:])==-right[0]
    return total,answer


@dataclass(frozen=True)
class Display:
    index:int
    start:int
    choices:tuple
    pages:int
    weight:F

    def __post_init__(self):
        if len(self.choices)<2 or self.pages<2:raise ValueError('insufficient rows or pages')
        if self.weight<=0:raise ValueError('nonpositive weight')
        if any(type(t) is not int or not 0<=t<self.pages for t in self.choices):
            raise ValueError('slot outside the display')

    @property
    def n(self):return len(self.choices)

    def coefficients(self,goal):
        n=self.n
        # Each pair gives the slope for a slot not chosen, then chosen, after reallocation.
        h=Counter(self.choices)
        z=F(1,self.pages)
        if goal=='C-Z':return [(-z,1-z)]*self.pages
        if goal!='J':raise ValueError('unsupported objective')
        return [(F(2*h[t],n-1)-z,F(2*(h[t]-1),n-1)-1-z) for t in range(self.pages)]

    def minimum(self,goal,known):
        h=self.choices
        options=self.coefficients(goal)
        orders=sorted(h)
        costs=[]
        for i in range(self.start,self.start+self.n):
            def contribution(t,v):
                return known[i,t]*v if (i,t) in known else min(F(0),v)
            entries=[(contribution(t,a),contribution(t,b)) for t,(a,b) in enumerate(options)]
            baseline=sum(a for a,b in entries)
            costs.append([baseline+entries[t][1]-entries[t][0] for t in orders])
        denominator=lcm(*(v.denominator for r in costs for v in r))
        terms=[[int(x*denominator) for x in row] for row in costs]
        total,match=assignment(terms)
        policy=[orders[t] for t in match]
        assert sorted(policy)==orders
        return F(total,denominator)*self.weight,policy


def prepare(views):
    cells=log.prepare(views)
    rows=[t for t in cells if t.selected]
    if any(t.grade is None for t in rows):raise ValueError('supply all selected grades')
    selected={(t.row,t.slot):t.grade for t in rows}
    units=[]
    start=0
    for g in views:
        n=len(g['chosen'])
        if n<2:continue
        w=rows[start].w
        unit=Display(len(units),start,tuple(g['chosen']),g['pages'],w)
        assert all(rows[start+i].w==w and rows[start+i].slot==t for i,t in enumerate(g['chosen']))
        units.append(unit)
        start+=n
    assert start==len(rows)
    return units,selected


def order(units,method):
    if method not in METHODS:raise ValueError('invalid order')
    scored=[]
    for unit in units:
        coeff=unit.coefficients('J')
        h=Counter(unit.choices)
        for i,selected in enumerate(unit.choices,unit.start):
            for t,(a,b) in enumerate(coeff):
                if t==selected:continue
                if method=='weight':width=F(1)
                elif method=='original':width=abs(a)
                else:
                    assert h[t]<unit.n
                    width=max(abs(a),abs(b)) if h[t] else abs(a)
                scored.append((-width*unit.weight,i,t,unit.index))
    return [(j,i,t) for q,i,t,j in sorted(scored)]


def report(views,additional,method='envelope',batch=1):
    if not __debug__:raise RuntimeError('enable assertions')
    if type(batch) is not int or batch<0:raise ValueError('negative or invalid batch')
    units,known=prepare(views)
    schedule=order(units,method)
    missing={(i,t) for j,i,t in schedule}
    for i,t,y in additional:
        if type(i) is not int or type(t) is not int or (i,t) not in missing:
            raise ValueError('need distinct eligible unchosen entries')
        missing.remove((i,t))
        known[i,t]=log.value(y)
    result={}
    for key in GOALS:
        parts=[g.minimum(key,known) for g in units]
        result[key]=dict(lower=log.number(sum(a for a,p in parts)),allocation=[p for a,p in parts])
    passed=all(F(v['lower']['exact'])>0 for v in result.values())
    return dict(both_positive=passed,results=result,missing=len(missing),
                next=[] if passed else [[i,t] for j,i,t in schedule if (i,t) in missing][:batch])


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--extra',type=Path)
    p.add_argument('--next',type=int,default=1)
    p.add_argument('--order',choices=METHODS,default='envelope')
    a=p.parse_args()
    views=json.loads(a.input.read_bytes(),parse_float=F)
    hidden=json.loads(a.extra.read_bytes(),parse_float=F) if a.extra else []
    print(json.dumps(report(views,hidden,a.order,a.next),indent=2,allow_nan=False))


if __name__=='__main__':main()
