"""Compare two linked masks before and after exchanging the C readings.

Input: two single-width grade CSVs with group,request,width,B,M,C,O.
For P then Q at the native total, the exchanged comparison pairs controls
by nominal full-prefix image totals. The arithmetic works for any two
masks. Matching totals is a property of the experimental design, not
something that can be inferred from the grade CSVs.
"""
import argparse
from collections import Counter
from fractions import Fraction as F
import json
from role_compare import grid,from_paths,convert


def cross(i,j):
    """Cells 0,1,2,3 code neither, C alone, M alone, both."""
    return (i & 2) | (j & 1), (j & 2) | (i & 1)


def exchange(matrix):
    if len(matrix)!=4 or any(len(row)!=4 for row in matrix):
        raise ValueError("expected a 4 by 4 transition matrix")
    out=[[0]*4 for _ in range(4)]
    for i,row in enumerate(matrix):
        for j,v in enumerate(row):
            a,b=cross(i,j)
            out[a][b]=v
    return out


def describe(matrix):
    first=second=movement=0
    sign=(0,-1,1,0)
    for i,row in enumerate(matrix):
        for j,w in enumerate(row):
            first+=w*sign[i]
            second+=w*sign[j]
            if i!=j:movement+=w
    return dict(first=first,second=second,shift=second-first,
                forward=matrix[1][2],reverse=matrix[2][1],
                neither_to_both=matrix[0][3],both_to_neither=matrix[3][0],
                movement=movement,matrix=matrix)


def compare(first,second):
    k,x=grid(first)
    z,y=grid(second)
    if k!=z:
        raise ValueError("width changed")
    if x.keys()!=y.keys():
        raise ValueError("request identifiers changed")
    sizes=Counter(g for g,_ in x.values())
    counts=Counter()
    a=Counter()
    b=Counter()
    overall=[F(0)]*4
    gains=F(0)
    binary=True
    for name,(g,(base,m,c,o)) in x.items():
        h,(base2,u,v,o2)=y[name]
        if h!=g:
            raise ValueError("sampling group changed")
        if base!=base2 or o!=o2:
            raise ValueError("B or O changed at a matched request")
        if any(t.denominator!=1 for t in (base,m,c,o,u,v)):
            binary=False
        w=F(100,len(sizes)*sizes[g])
        for j,d in enumerate((m-c,u-v,m-v,u-c)):
            overall[j]+=w*d
        if base>=o:
            continue
        gains+=w*(o-base)
        edges=sorted({base,o,*(t for t in (m,c,u,v) if base<t<o)})
        for lo,hi in zip(edges,edges[1:]):
            mx,cx,my,cy=[int(t>=hi) for t in (m,c,u,v)]
            da,db=my-mx,cx-cy
            i,j=2*mx+cx,2*my+cy
            # Two standardizations of the same four bits.
            assert abs(da+db)+abs(da-db)==2*(i!=j)
            mass=w*(hi-lo)
            counts[i,j]+=mass
            a[g]+=mass*da
            b[g]+=mass*db
    matrix=[[counts.get((i,j),F(0)) for j in range(4)] for i in range(4)]
    raw=describe(matrix)
    swapped=describe(exchange(matrix))
    assert exchange(swapped["matrix"])==matrix
    assert raw["movement"]==swapped["movement"]
    assert raw["forward"]==swapped["neither_to_both"]
    assert raw["reverse"]==swapped["both_to_neither"]
    assert raw["neither_to_both"]==swapped["forward"]
    assert raw["both_to_neither"]==swapped["reverse"]
    assert sum(counts.values())==gains
    ma,cb=sum(a.values(),F(0)),sum(b.values(),F(0))
    assert raw["shift"]==ma+cb and swapped["shift"]==ma-cb
    assert overall[0]+overall[1]==overall[2]+overall[3]
    lower=sum((max(abs(a[g]),abs(b[g])) for g in sizes),F(0))
    assert 2*lower==sum(abs(a[g]+b[g])+abs(a[g]-b[g]) for g in sizes)
    assert max(abs(ma),abs(cb))<=lower<=raw["movement"]<=gains
    return dict(width=k,requests=len(x),groups=len(sizes),binary=binary,
                equal_size=len(set(sizes.values()))==1,unit="points over the full panel",
                gain=gains,a=ma,b=cb,group_lower=lower,common=raw,crossed=swapped,
                overall=dict(first=overall[0],second=overall[1],
                             crossed_first=overall[2],crossed_second=overall[3]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",nargs=2,metavar="CSV",help="first and second mask")
    parser.add_argument("--exact",action="store_true",help="print fractions as strings")
    args=parser.parse_args()
    try:
        result=compare(*from_paths(args.files))
        print(json.dumps(result,default=lambda v:convert(v,args.exact),
                         indent=2,allow_nan=False))
    except (OSError,ValueError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep assertions enabled")
    main()
