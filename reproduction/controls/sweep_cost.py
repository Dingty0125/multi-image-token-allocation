"""Independent exact cost check. Run from the reconstruction directory.

An edge in the residual graph is priced by the cheapest legal split.
Metric closure and subset DP allow nonterminal connector vertices.
"""
from itertools import combinations
from .four_widths import size


def costs(h,positive,restricted=False):
    n=size(h)
    mod=n//4
    terms=[0]+[i*h for i in range(4,8)]
    vertices=terms if restricted else list(range(mod))
    index={r:j for j,r in enumerate(vertices)}
    infinity=1000*n
    width=len(vertices)
    w=[[infinity]*width for _ in vertices]
    for a in range(width):
        w[a][a]=0
    # Enumerate splits rather than use a formula for the cheapest edges.
    for i in range(int(positive),n+1):
        a=index.get(i%mod)
        if a is None:
            continue
        for k in range(int(positive),n+1):
            b=index.get(-k%mod)
            if b is not None and i+k<w[a][b]:
                w[a][b]=w[b][a]=i+k
    # Shortest paths, including paths using any number of Steiner vertices.
    for mid,row in enumerate(w):
        for dist in w:
            gap=dist[mid]
            for b,d in enumerate(row):
                if gap+d<dist[b]:
                    dist[b]=gap+d
    # f[mask][v] is the cost of a tree spanning the selected targets and v.
    f={1<<j:w[index[r]][:] for j,r in enumerate(terms[1:])}
    for count in range(2,len(terms)):
        for group in combinations(range(len(terms)-1),count):
            mask=sum(1<<x for x in group)
            best=[infinity]*width
            part=(mask-1)&mask
            while part:
                rest=mask^part
                if part<rest:
                    for v,c in enumerate(f[part]):
                        best[v]=min(best[v],c+f[rest][v])
                part=(part-1)&mask
            f[mask]=[min(a+b for a,b in zip(best,row,strict=True)) for row in w]
    return f[(1<<(len(terms)-1))-1][index[0]]

