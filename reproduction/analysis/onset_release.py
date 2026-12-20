"""Exact net-switch possibilities under alternative releases of a measured binary panel."""
from collections import Counter,defaultdict
from itertools import permutations
import json

from onset_example import compare,example,photo_bounds


def change(x,y):
    assert len(x)==len(y)<=8
    steps=list(zip(x,y,strict=True))
    return (sum(a!=b for a,b in steps),
            sum((a==1 and b==2)-(a==2 and b==1) for a,b in steps))


def possibilities(x,y):
    """Fix the first order. Every feasible table labels its slots with some permutation of y."""
    if len(x)!=len(y) or len(x)>8 or not all(type(z) is int and z in range(4) for z in (*x,*y)):
        raise ValueError("supply equal lists of at most eight cells from 0 to 3")
    return {change(x,t) for t in set(permutations(y))}


def join(a,b):
    return {(w+u,n+v) for w,n in a for u,v in b}


def linked(p,q):
    """Each pair preserves the same gain set. The within-pair control histograms may be rematched."""
    p,q=list(p),list(q)
    whole=compare(p,q)
    if not whole["binary"]:raise ValueError("binary grades required")
    bins=defaultdict(list)
    by_id={x[1]:x for x in q}
    pair_sizes=Counter(x[0] for x in p)
    if max(pair_sizes.values())>8:raise ValueError("at most eight records per pair")
    def bit(v):return int(float(v))
    def cell(x):return 2*bit(x[4])+bit(x[5])
    for row in p:
        if bit(row[6])>bit(row[3]):
            bins[row[0]].append((cell(row),cell(by_id[row[1]])))
    all_options=local_options={(0,0)}
    total=net=0
    hist=[]
    for g,rows in sorted(bins.items()):
        x,y=map(tuple,zip(*rows))
        moves,signed=change(x,y)
        total+=moves
        net+=signed
        options=possibilities(x,y)
        all_options=join(all_options,options)
        local_options=join(local_options,{z for z in options if z[0]==moves})
        hist.append((len(x),len({t for w,t in options}),len({t for w,t in options if w==moves})))
    m=whole["counts"]
    assert sum(k[0] for k in hist)==sum(map(sum,m))
    assert (total,net)==(sum(m[i][j] for i in range(4) for j in range(4) if i!=j),m[1][2]-m[2][1])
    assert (total,net) in local_options and local_options<=all_options
    return dict(gain_pairs=len(hist),moved=total,observed=net,
                margins=sorted({n for w,n in all_options}),
                pooled_movement=sorted({n for w,n in all_options if w==total}),
                pair_movement=sorted({n for w,n in local_options}),
                variable_pairs=[sum(t[i]>1 for t in hist) for i in (1,2)])


def analyze():
    p,q=example()
    lo,second,net,hi=photo_bounds(compare(p,q)["counts"])
    release=linked(p,q)
    assert net==release["observed"]
    return dict(per_pair=release,pooled_extremes=[[lo,hi],[second,hi]])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(analyze(),indent=2,sort_keys=True))
