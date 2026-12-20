"""Exact conditional workload profiles on a frozen, uniformly weighted cohort."""
from collections import defaultdict
from bisect import bisect_right
from fractions import Fraction as F
from itertools import pairwise

HALF=F(1,2)
READOUT=(HALF,F(4,5),F(9,10),F(19,20))
DIRECTIONS=('early','late')


def mean(xs):
    xs=list(xs)
    assert xs
    return sum(xs,F())/len(xs)


def strata(signatures):
    groups=defaultdict(list)
    for i,k in enumerate(signatures):groups[k].append(i)
    assert groups
    return [ids for _,ids in sorted(groups.items())]


def orders(groups,priority):
    assert sorted(i for row in groups for i in row)==list(range(len(priority)))
    assert all(row for row in groups)
    return {k:[sorted(ids,key=lambda i:(sign*priority[i],i)) for ids in groups]
            for k,sign in zip(DIRECTIONS,(-1,1),strict=True)}


def allocate(rows,p):
    """Return per-gallery probability of H. The index tie break stays ascending on both arms."""
    assert 0<=p<=1
    n=sum(map(len,rows))
    x=[None]*n
    for ids in rows:
        r=p*len(ids)
        for j,i in enumerate(ids):
            assert x[i] is None
            x[i]=min(F(1),max(F(),r-j))
        assert sum(x[i] for i in ids)==r
    assert mean(x)==p
    return x


def knots(groups):
    return sorted({F(k,len(ids)) for ids in groups for k in range(len(ids)+1)})


def curve(rows,start,gap):
    """Integrate the selected marginal value on every open segment between breakpoints."""
    slopes=defaultdict(F)
    for ids in rows:
        m=len(ids)
        for k,i in enumerate(ids):
            rate=gap[i]*F(m,len(gap))
            slopes[F(k,m)]+=rate
            slopes[F(k+1,m)]-=rate
    at=start
    speed=F()
    last=F()
    path={}
    for t,s in sorted(slopes.items()):
        at+=speed*(t-last)
        path[t]=at
        last=t
        speed+=s
    assert not speed and last==1 and path[0]==start and path[1]==start+mean(gap)
    return path


def evaluate(path,t):
    if t in path:return path[t]
    assert 0<t<1
    grid=list(path)
    j=bisect_right(grid,t)
    a,b=grid[j-1:j+1]
    return path[a]+(path[b]-path[a])*(t-a)/(b-a)


def positive_regions(paths):
    """Connected components of the strict intersection. The endpoints 0 and 1 are excluded."""
    assert paths and all(list(k)==list(paths[0]) for k in paths)
    regions=[]
    for a,b in pairwise(paths[0]):
        left,right=a,b
        for y in paths:
            if y[a]<=0 and y[b]<=0:
                right=a
                break
            if min(y[a],y[b])<=0:
                root=a-y[a]*(b-a)/(y[b]-y[a])
                assert a<=root<=b
                if y[a]<=0:left=max(left,root)
                else:right=min(right,root)
        if right>left:
            if regions and left==a==regions[-1][-1] and all(y[a]>0 for y in paths):
                regions[-1][-1]=right
            else:
                regions.append([left,right])
    for x,y in regions:
        assert all(evaluate(k,(x+y)/2)>0 for k in paths)
        for t in (x,y):
            assert t in (0,1) or min(evaluate(k,t) for k in paths)==0
    return regions


def crossing(paths,level):
    """Strictly above and below a common comparator, with the direction retained."""
    a,b=(paths[z] for z in DIRECTIONS)
    assert a[0]==b[0] and a[1]==b[1]
    return {k:[{t:s*(v-level) for t,v in a.items()},{t:s*(level-v) for t,v in b.items()}]
            for k,s in zip(DIRECTIONS,(1,-1),strict=True)}


def intervals(paths):
    return {k:[dict(left=float(x),right=float(y),exact=[str(x),str(y)])
               for x,y in positive_regions(pair)] for k,pair in paths.items()}


def box_total(weights,boxes):
    """weights multiply differences H−M, each box is already net of identical answer calls."""
    assert len(boxes)==len(weights)>0
    def pivot(w,b):
        assert b[3]<=b[1]<=b[0]<=b[2]<=b[4]
        return tuple(w*b[j] for j in ((0,1,2,3,4) if w>=0 else (0,2,1,4,3)))
    z=[mean(row) for row in zip(*(pivot(w,b) for w,b in zip(weights,boxes,strict=True)),strict=True)]
    assert z[3]<=z[1]<=z[0]<=z[2]<=z[4]
    return z


def analyze(groups,table,shared,include_cells=True):
    """Return rational witnesses and all crossing regions, including intersections across cells."""
    grid=knots(groups)
    out=dict(blocks=groups,knots=list(map(float,grid)),exact=list(map(str,grid)),cells={},
             orders={},common={})
    families=set.intersection(*(set(v['rivals']) for v in table.values()))
    pool={tag:{b:{k:[] for k in DIRECTIONS} for b in sorted(families)} for tag in shared}
    for name,data in table.items():
        h,m=data['H'],data['M']
        gap=[a-b for a,b in zip(h,m,strict=True)]
        assert gap==[z[0] for z in data['boxes']]
        start=mean(m)
        assert len(gap)==sum(map(len,groups))
        result=out['cells'][name]=dict(rivals={b:float(x) for b,x in data['rivals'].items()},
            H=float(mean(h)),M=float(start),series={},D=list(map(float,gap)),
            D_exact=list(map(str,gap)))
        if include_cells:result['units']={k:list(map(float,v)) for k,v in [('H',h),('M',m)]}
        for tag,priority in dict(optimal=gap,**shared).items():
            layout=orders(groups,priority)
            if tag=='optimal':result['order']=layout
            else:assert out['orders'].setdefault(tag,layout)==layout
            paths={k:curve(ids,start,gap) for k,ids in layout.items()}
            if tag=='optimal':
                top,bot=(paths[z] for z in DIRECTIONS)
                assert all(bot[t]<=start+t*mean(gap)<=top[t] for t in grid)
            assert all(bot[t]<=y[t]<=top[t] for t in grid for y in paths.values())
            regions={}
            for b,target in data['rivals'].items():
                cr=crossing(paths,target)
                regions[b]=intervals(cr)
                if tag in pool and b in families:
                    for k,v in cr.items():pool[tag][b][k].extend(v)
            samples={}
            for p in READOUT:
                x,y=[allocate(layout[k],p) for k in DIRECTIONS]
                a,b=[mean(q+r*d for q,r,d in zip(m,arm,gap,strict=True)) for arm in (x,y)]
                assert a==evaluate(paths['early'],p) and b==evaluate(paths['late'],p)
                delta=box_total([u-v for u,v in zip(x,y,strict=True)],data['boxes'])
                assert delta[0]==a-b
                samples[str(p)]=dict(early=float(a),late=float(b),independent=float(start+p*mean(gap)),
                                     net=list(map(float,delta)),difference_exact=str(a-b))
            result['series'][tag]=dict(paths={k:[float(y[t]) for t in grid] for k,y in paths.items()},
                                       opposite=regions,samples=samples)
    for tag,targets in pool.items():
        out['common'][tag]={b:intervals(pair) for b,pair in targets.items()}
    return out
