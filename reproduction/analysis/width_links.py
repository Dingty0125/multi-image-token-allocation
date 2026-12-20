"""Sharp directional switch counts under progressively more detailed outcome tables."""
import json
from itertools import product
from . import rates,receipt_rates
from .portable_panels import yield_rows,RATES,EXPANDED

PANELS=RATES[:4]+EXPANDED
LEVELS=('pooled','group','endpoints','common')
KEYS=('n','a','b','k','x','y','u','v','observed')


def overlap(n,x,y):
    assert 0<=x<=n and 0<=y<=n
    return max(0,x+y-n),min(x,y)


def linked(a,b,k,x,y):
    """X and Y must be subsets of the two gain sets of size a,b and intersection k."""
    assert 0<=k<=min(a,b) and 0<=x<=a and 0<=y<=b
    return max(0,x+y-a-b+k),min(x,y,k)


def count(block,forward):
    assert len(block)==8
    tag=(0,1) if forward else (1,0)
    la,lb,set_x,set_y=[set() for _ in range(4)]
    for j,((b,m,c,o),(B,M,C,O)) in enumerate(block):
        if not b and o:
            la.add(j)
            if (m,c)==tag:set_x.add(j)
        if not B and O:
            lb.add(j)
            if (C,M)==tag:set_y.add(j)
    return (len(block),len(la),len(lb),len(la&lb),len(set_x),len(set_y),
            len(set_x&lb),len(set_y&la),len(set_x&set_y))


def summarize(rows):
    def bounds(row):
        n,a,b,k,x,y,u,v,w=row
        vals=[overlap(n,x,y),linked(a,b,k,x,y),overlap(k,u,v)]
        assert all(l<=w<=h for l,h in vals)
        return vals
    totals=list(map(sum,zip(*rows,strict=True)))
    intervals=[overlap(totals[0],*totals[4:6])]
    by_pair=[bounds(row) for row in rows]
    for level in range(3):
        intervals.append(tuple(sum(v[level][j] for v in by_pair) for j in range(2)))
    assert all(p[0]<=q[0]<=totals[-1]<=q[1]<=p[1] for p,q in zip(intervals,intervals[1:]))
    forced=[int(sum(v[j][0]>0 for v in by_pair)) for j in range(3)]
    return dict(totals=dict(zip(KEYS,totals)),ranges={k:list(t) for k,t in zip(LEVELS,intervals)},
                forcing_pairs=dict(zip(LEVELS[1:],forced)),with_switch=sum(row[-1]>0 for row in rows))


def signed_bounds(a,b,k,x,y,u,v):
    """Sharp net of forward and reverse matches. Sets of sizes a and b share k slots."""
    assert 0<=k<=min(a,b) and min(x,y,u,v)>=0 and x+u<=a and y+v<=b
    union=a+b-k
    return max(-min(u,v,k),x+y-union),min(min(x,y,k),union-u-v)


def instances(f,r):
    n,a,b,k,x,y,i,j,_=f
    assert f[:4]==r[:4]
    u,v,p,q=r[4:8]
    return [(n,n,n,x,y,u,v),(a,b,k,x,y,u,v),(k,k,k,i,j,p,q)]


def signed(f,r):
    pooled=[list(map(sum,zip(*rows,strict=True))) for rows in (f,r)]
    bounds=[signed_bounds(*instances(*pooled)[0])]
    by_pair=[instances(*p) for p in zip(f,r,strict=True)]
    for j in range(3):
        pts=[signed_bounds(*t[j]) for t in by_pair]
        bounds.append(tuple(map(sum,zip(*pts,strict=True))))
    obs=pooled[0][-1]-pooled[1][-1]
    assert all(lo<=obs<=hi for lo,hi in bounds)
    assert all(l<=x<=y<=h for (l,h),(x,y) in zip(bounds,bounds[1:]))
    return dict(observed=obs,ranges={k:list(t) for k,t in zip(LEVELS,bounds)})


def calculate(key,field,schedule):
    assert key in PANELS and field in ('score','exact') and schedule in ('fixed','native')
    family=receipt_rates if key in EXPANDED else rates
    z=family.read(family.DATA/(key+'.json.gz'))
    table=list(yield_rows(z,field,schedule))
    blocks={}
    for i in range(0,len(table),2):
        (g,uid,w,*lo),(group,identifier,width,*hi)=table[i:i+2]
        assert g==group and uid==identifier==str(i//2) and (w,width)==(96,384)
        assert set(lo+hi)<={0,1}
        blocks.setdefault(g,[]).append((lo,hi))
    assert len(blocks)==z['groups']
    parsed=[[count(rows,flag) for rows in blocks.values()] for flag in (True,False)]
    choices=dict(forward=summarize(parsed[0]),reverse=summarize(parsed[1]))
    for k in ('n','a','b','k'):
        assert choices['forward']['totals'][k]==choices['reverse']['totals'][k]
    decision={}
    for lev in LEVELS:
        f,b=[choices[k]['ranges'][lev] for k in ('forward','reverse')]
        decision[lev]='forward' if f[0]>b[1] else 'reverse' if b[0]>f[1] else 'no separation'
    return dict(**choices,separation=decision,signed=signed(*parsed))


def report():
    return {field:{key+'.'+tag:calculate(key,field,tag) for key,tag in product(PANELS,('fixed','native'))}
            for field in ('score','exact')}


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    print(json.dumps(report(),indent=2))
