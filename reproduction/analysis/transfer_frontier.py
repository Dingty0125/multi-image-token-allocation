"""Exact ranges for a linear diagnostic at an own-score constraint. No model dependencies."""
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from itertools import accumulate
import json

ZERO=F(0)


@dataclass(frozen=True)
class Witness:
    """Independent choices, with at most one two-action mixture."""
    x:F
    y:F
    slots:tuple
    extra:tuple
    slope:F

    def plain(self):
        return dict(x=str(self.x),y=str(self.y),slots=list(self.slots),extra=list(map(str,self.extra)),
                    slope=str(self.slope))

    def brief(self):
        b=self.plain()
        h=sha256(json.dumps(b,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        return dict(c=float(self.x),value=float(self.y),c_exact=b['x'],value_exact=b['y'],dual=b['slope'],
                    mixed=bool(self.extra),sha256=h)


def lower(v):
    """Original indices on the lower convex boundary. Break equal-point ties by index."""
    assert v
    rank=sorted(range(len(v)),key=lambda j:(*v[j],j))
    path=[]
    for j in rank:
        x,y=v[j]
        if path and x==v[path[-1]][0]:continue
        while len(path)>=2:
            xa,ya=v[path[-2]]
            xb,yb=v[path[-1]]
            if (y-yb)*(xb-xa)>(yb-ya)*(x-xb):break
            path.pop()
        path.append(j)
    return path


class Chain:
    """Lower edge of a sum of finite planar convex hulls, retaining a primal realization."""
    def __init__(self,rows,sign):
        assert sign in (-1,1) and rows
        self.sign=sign
        self.rows=[[(F(x),sign*F(y)) for x,y in r] for r in rows]
        paths=[lower(r) for r in self.rows]
        self.base=tuple(p[0] for p in paths)
        x0,y0=self.point(self.base,())
        edges=[]
        for i,path in enumerate(paths):
            for a,b in zip(path,path[1:]):
                u,v=self.rows[i][a]
                x,y=self.rows[i][b]
                edges.append(((y-v)/(x-u),i,a,b,x-u,y-v))
        edges.sort()
        self.edges=edges
        self.x=list(accumulate((e[4] for e in edges),initial=x0))
        self.y=list(accumulate((e[5] for e in edges),initial=y0))
        self.best=self.y.index(min(self.y))
        assert self.x[-1]==sum(max(u for u,_ in row) for row in self.rows)
        assert self.y[self.best]==sum(min(v for _,v in row) for row in self.rows)
        assert all(x<y for x,y in zip(self.x,self.x[1:]))

    def point(self,slots,extra):
        x=y=ZERO
        for j,(row,index) in enumerate(zip(self.rows,slots,strict=True)):
            u,v=row[index]
            if extra and extra[0]==j:
                _,t,p=extra
                assert 0<p<1 and t!=index
                a,b=row[t]
                u,v=(1-p)*u+p*a,(1-p)*v+p*b
            x+=u
            y+=v
        return x,y

    def witness(self,x,multiplier=None):
        """Replay choices, then prove optimality via a scalar minimization on every original row."""
        assert self.x[0]<=x<=self.x[-1]
        pos=bisect_right(self.x,x)-1
        slots=list(self.base)
        for _,j,u,v,_,_ in self.edges[:pos]:
            assert slots[j]==u
            slots[j]=v
        extra=()
        y=self.y[pos]
        if x!=self.x[pos]:
            _,j,u,v,w,d=self.edges[pos]
            assert slots[j]==u
            f=(x-self.x[pos])/w
            extra=(j,v,f)
            y+=d*f
        if multiplier is None:
            multiplier=self.edges[min(pos,len(self.edges)-1)][0] if self.edges else ZERO
        dual=sum(min(v-multiplier*u for u,v in row) for row in self.rows)
        assert y==dual+multiplier*x
        assert (x,y)==self.point(slots,extra)
        return Witness(x,self.sign*y,tuple(slots),extra,multiplier)

    def optimize(self,floor,exact):
        """Minimize sign times the objective subject to own score equal to or at least floor."""
        k=F(floor)
        if k>self.x[-1] or exact and k<self.x[0]:return None
        if not exact and k<=self.x[self.best]:
            return self.witness(self.x[self.best],ZERO)
        w=self.witness(k)
        assert exact or w.slope>=0
        return w

    def failure(self):
        """Largest x where sign times the objective can be nonpositive, including ties."""
        if self.y[-1]<=0:return self.witness(self.x[-1])
        if self.y[self.best]>0:
            assert self.witness(self.x[self.best],ZERO).y*self.sign>0
            return None
        j=max(i for i,y in enumerate(self.y) if y<=0)
        slope=self.edges[j][0]
        assert slope>0
        out=self.witness(self.x[j]-self.y[j]/slope,slope)
        assert out.y==0 and out.x<self.x[-1]
        return out


def envelope(rows,floors,include_actions=False):
    """Rows contain weighted pairs (own utility, signed contrast) for each allowed action."""
    projected=[]
    for sign in (1,-1):
        edge=Chain(rows,sign)
        def pack(entry):
            if entry is None:return None
            d=entry.brief()
            if include_actions:d['witness']=entry.plain()
            return d
        limits={k:{mode:pack(edge.optimize(v,mode=='exact')) for mode in ('exact','floor')}
                   for k,v in floors.items()}
        projected.append(dict(domain=[str(edge.x[0]),str(edge.x[-1])],edges=len(edge.edges),
                         last=pack(edge.failure()),limits=limits))
    lo,hi=projected
    assert lo['domain']==hi['domain']
    for k in floors:
        for mode in ('exact','floor'):
            u=lo['limits'][k][mode]
            v=hi['limits'][k][mode]
            assert (u is None)==(v is None)
            if u is not None:
                assert F(u['value_exact'])<=F(v['value_exact'])
    return dict(lower=lo,upper=hi)
