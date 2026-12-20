"""Balanced width envelopes for distinct requests on one ordered pair of pages.

An increment of j means j extra positions on each page.  P optimizes a list of
widths fixed before the random order.  F can match widths to individual requests.
The objective comparison uses exact integers for the recorded binary64 grades.
"""
from fractions import Fraction
from itertools import combinations_with_replacement
from math import isfinite

BUDGET=192
BASE=384
OLD=(0,96,192)
ANCHORS=(0,48,96,192)


def spread(n):
    assert type(n) is int and n>=1
    q,r=divmod(BUDGET,n)
    plan=(q+1,)*r+(q,)*(n-r)
    assert sum(plan)==BUDGET and max(plan)-min(plan)<=1
    return plan


def menu(n):
    return tuple(sorted(set(ANCHORS)|set(spread(n))))


def exact_values(grades,items):
    assert items and tuple(sorted(set(items)))==tuple(items) and items[0]==0
    assert all(type(j) is int and j>=0 for j in items)
    G=[tuple(float(x) for x in row) for row in grades]
    assert G and all(len(r)==len(items) for r in G)
    assert all(isfinite(x) and 0<=x<=1 for r in G for x in r)
    pairs=[[x.as_integer_ratio() for x in row] for row in G]
    unit=max(d for row in pairs for _,d in row)
    assert all(unit%d==0 for row in pairs for _,d in row)
    return tuple(tuple(x*(unit//d) for x,d in row) for row in pairs),unit


def programs(payoffs,items,cap):
    """Exact-cost states. An absent key has value minus infinity."""
    assert type(cap) is int and cap>=0
    reachable={0:(0,())}
    for row in payoffs:
        nxt={}
        for spent,(grade,path) in reachable.items():
            for cost,value in zip(items,row,strict=True):
                b=spent+cost
                if b>cap:break
                a=grade+value
                best=nxt.get(b)
                branch=path+(cost,)
                if best is None or a>best[0] or (a==best[0] and branch<best[1]):
                    nxt[b]=(a,branch)
        reachable=nxt
        assert 0 in reachable and len(reachable)<=cap+1
    return reachable


def envelopes(grades,items,cap=BUDGET,enumerate_p=False):
    """Return capped and exact-budget optima, and the zero-cost control."""
    items=tuple(items)
    pay,unit=exact_values(grades,items)
    idx={x:i for i,x in enumerate(items)}
    n=len(pay)
    col=tuple(map(sum,zip(*pay,strict=True)))
    blind=programs([col]*n,items,cap)
    targeted=programs(pay,items,cap)
    assert set(blind)==set(targeted)
    for b in blind:
        assert blind[b][0]<=n*targeted[b][0]
        assert tuple(sorted(blind[b][1]))==blind[b][1]
    if enumerate_p:
        brute={}
        for seq in combinations_with_replacement(items,n):
            b=sum(seq)
            if b>cap:continue
            v=sum(col[idx[i]] for i in seq)
            if b not in brute or v>brute[b][0]:brute[b]=(v,seq)
        assert brute==blind

    def summarize(states,b,independent):
        if b not in states:return None
        num,path=states[b]
        scale=n*unit*(n if independent else 1)
        assert sum(path)==b and len(path)==n
        verify=sum((col if independent else pay[i])[idx[j]] for i,j in enumerate(path))
        assert verify==num and 0<=num<=scale
        return dict(score=float(Fraction(num,scale)),spend=b,sites=BASE*n+2*b,path=list(path))

    result={}
    for key,states in [('P',blind),('F',targeted)]:
        b=min(states,key=lambda j:(-states[j][0],j))
        table={flag:summarize(states,c,key=='P') for flag,c in [('cap',b),('exact',cap),('zero',0)]}
        assert table['cap']['score']>=table['zero']['score']
        if cap in states:assert table['cap']['score']>=table['exact']['score']
        result[key]=table
    assert result['P']['zero']==result['F']['zero']
    for term in ('zero','exact','cap'):
        if result['P'][term] is not None:assert result['P'][term]['score']<=result['F'][term]['score']
    return result


def solve(grades,items,nested=False,check=False):
    """Fixed study menu with additional, physically scored balanced reads."""
    n=len(grades)
    items=tuple(items)
    assert menu(n)==items
    cols={price:[float(row[i]) for row in grades] for i,price in enumerate(items)}
    mean={key:sum(col)/n for key,col in cols.items()}
    scores={}
    previous={}
    for tag,cost in [('old',OLD),('anchor',ANCHORS),('whole',items)]:
        if tag!='whole' and not nested:continue
        if cost in previous:
            res=previous[cost]
        else:
            res=envelopes(list(zip(*(cols[k] for k in cost),strict=True)),cost,enumerate_p=check)
            previous[cost]=res
        scores[tag]=res
    whole=scores['whole']
    def expected(plan):
        assert len(plan)==n and sum(plan)==BUDGET
        return sum(mean[p] for p in plan)/n
    base=mean[0]
    W=mean[BUDGET]
    equal=expected(spread(n))
    one=expected((BUDGET,)+(0,)*(n-1))
    two=expected((96,96)+(0,)*(n-2)) if n>1 else W
    assert max(equal,one,two)<=whole['P']['exact']['score']+1e-12
    assert abs(whole['P']['zero']['score']-base)<1e-12
    if nested:
        for key in ('P','F'):
            for term in ('cap','exact'):
                rows=[scores[tag][key][term]['score'] for tag in ('old','anchor','whole')]
                assert rows==sorted(rows)
        assert max(one,two)<=scores['old']['P']['exact']['score']+1e-12
    return dict(base=base,wide=W,spread=equal,widen=one,extra=two,ceilings=scores)
