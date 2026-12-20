"""Exact short lists of request pairs with equal order, pair and type marginals."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from itertools import permutations,combinations_with_replacement
from functools import lru_cache
from pathlib import Path
import json
from . import order_types as t

V=t.V
COUNTS=(1,2)
FILE='order-short.json'


@lru_cache(None)
def tables(k):
    """Decompose an integral regular bipartite multigraph into k perfect matchings."""
    assert k in COUNTS
    perms=[p for p in permutations(V) if all(i!=j for i,j in enumerate(p))]
    result=set()
    for batch in combinations_with_replacement(perms,k):
        matrix=tuple(tuple(sum(x[i]==j for x in batch) for j in V) for i in V)
        assert all(sum(x)==k for x in (*matrix,*zip(*matrix)))
        result.add(matrix)
    return tuple(sorted(result))


def works(q,labels):
    if any(q[i][i] for i in V):return False
    def mass(i,j):
        return q[i][j]+q[j][i]
    if mass(0,1)!=mass(2,3):return False
    if len({mass(i,j) for i in (0,1) for j in (2,3)})!=1:return False
    count=Counter()
    for i,j in permutations(V,2):count[labels[i],labels[j]]+=q[i][j]
    return all(v==count[b,a] for (a,b),v in count.items())


def calculate(unit,k,q):
    """Compute all twelve margins from the literal session list, independently of the polygon."""
    assert works(q,unit.types)
    sessions=[(i,j) for i,j in permutations(V,2) for _ in range(q[i][j])]
    assert len(sessions)==4*k
    result=[]
    for c in t.CELLS:
        a=unit.cases[c].table
        short=unit.lines[c].control['Short']
        x=t.mean((a[i][i]+a[i][j])/2 for i,j in sessions)
        y=t.mean((a[j][j]+a[j][i])/2 for i,j in sessions)
        result += [x-short,short-y]
    return tuple(result)


def menus(book,k):
    return [[(q,calculate(u,k,q)) for q in tables(k) if works(q,u.types)] for u in book]


def coordinates(unit,k,q):
    """Replace any invisible checkerboard component by zero for grade replay only."""
    def z(i,j):return F(q[i][j]-q[j][i],4*k)
    p=F(q[0][1]+q[1][0],2*k)
    if not unit.code:return p,F(),F()
    if unit.code==2:return p,z(0,1),z(2,3)
    u,_,w,h=(0,1,2,3) if unit.types[0]==unit.types[1] else (2,3,0,1)
    return p,z(u,w),z(u,h)


def verify(book,k,options,proposal):
    assert proposal['k']==k and proposal['order']==[list(q) for q in t.SIDES]
    prices=list(map(F,proposal['prices']))
    assert len(prices)==12 and min(prices)>=0 and sum(prices)==1
    selected=[]
    coords=[]
    archives=[]
    moved=cases=0
    for unit,candidates,row in zip(book,options,proposal['lists'],strict=True):
        j=row['index']
        assert type(j) is int and 0<=j<len(candidates)
        q,values=candidates[j]
        selected.append(values)
        assert row['X']==[[i,h] for i,h in permutations(V,2) for _ in range(q[i][h])]
        assert row['Y']==[[h,i] for i,h in row['X']]
        assert works(q,unit.types)
        p,x,y=coordinates(unit,k,q)
        actual=[[F(v,4*k) for v in l] for l in q]
        opposite=list(map(list,zip(*actual)))
        x1,y1=t.check.check_matrix(actual),t.check.check_matrix(opposite)
        # For a fixed recipient all suppliers of an identical type give the same call.
        # Therefore the reduction preserves the action distribution, including uncertainty flags.
        reduced=t.couple(unit,p,x,y)
        for key,raw in [('X',x1),('Y',y1)]:
            for h in V:
                for label in set(unit.types):
                    ii=[i for i in V if unit.types[i]==label]
                    assert sum(raw[i][h] for i in ii)==sum(reduced[key][i][h] for i in ii)
        assert t.diagnostics(unit,dict(X=x1,Y=y1))==t.diagnostics(unit,reduced)
        coords.append((p,x,y))
        count=sum(abs(q[i][h]-q[h][i]) for i,h in t.EDGES)
        moved+=count
        cases+=int(count>0)
        best=max(t.dot(prices,m) for _,m in candidates)
        archives.append(dict(best=best,price=t.dot(prices,values),moves=count,
                             options=len(candidates),margins=values))
    lower=[t.mean(col) for col in zip(*selected)]
    upper=t.mean(row['best'] for row in archives)
    assert min(lower)<=t.dot(prices,lower)<=upper
    witness=t.replay(book,coords)
    del witness['joint_tv'],witness['cases_moving']
    total=4*k*len(book)
    witness.update(sessions=total,session_edits=moved,joint_tv=F(moved,total),cases_moving=cases)
    for (c,sign),value in zip(t.SIDES,lower,strict=True):
        term='X_above' if sign==1 else 'K_above'
        assert value==witness['cells'][c]['crossings']['Short'][term]['difference']
    flags={key:min(r['crossings']['Short'][key] for r in witness['cells'].values())
           for key in ('first','any_tie')}
    result=dict(k=k,counts=len(tables(k)),low=min(lower),high=upper,gap=upper-min(lower),
                verdict='feasible' if min(lower)>0 else 'impossible' if upper<=0 else 'unresolved',
                **flags,witness=witness)
    return result,archives


def run(root=t.data.DATA):
    book=t.read(root)
    records=json.loads((root/FILE).read_bytes())
    summary={}
    cert={}
    for k in COUNTS:
        key=str(k)
        result,archive=verify(book,k,menus(book,k),records[key])
        if k==1:
            from . import order_branches
            query=json.loads((root/order_branches.FILE).read_bytes())
            extra=order_branches.verify(menus(book,k),query)
            assert result['low']<=extra['upper']<=0
            result['relaxed_high']=result['high']
            result['branch']=extra
            result['high']=extra['upper']
            result['gap']=result['high']-result['low']
            result['verdict']='impossible'
        summary[key]=result
        cert[key]=dict(result=result,cases=archive)
    return t.score.floating(summary),cert


def main():
    if not __debug__:raise RuntimeError('keep checks enabled')
    p=ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=t.data.DATA)
    p.add_argument('--out',type=Path)
    p.add_argument('--certificates',type=Path)
    args=p.parse_args()
    a,b=run(args.data)
    if args.certificates:
        with args.certificates.open('xb') as f:f.write(t.data.packed(b))
    text=json.dumps(a,allow_nan=False,indent=2)
    if args.out:
        with args.out.open('x') as f:f.write(text+'\n')
    else:print(text)


if __name__=='__main__':main()
