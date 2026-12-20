"""Exact finite bounds from arm scores, all paired success tables or all triples."""
from itertools import combinations, product

# Row order is B,O. Columns are M,C. Arm order in flattened tables is B,O,M,C.
BITS=tuple(product((0,1),repeat=4))
NAMES=('net','only_M','only_C','both','neither')


def counts(requests):
    out=[0]*16
    for b,m,c,o in requests:
        assert {b,o,m,c}<={0,1}
        out[8*b+4*o+2*m+c]+=1
    return tuple(out)


def margins(t,order):
    """Joint successes on all nonempty subsets through order, plus the B,O table."""
    assert len(t)==16 and all(type(x) is int and x>=0 for x in t)
    assert order in (1,2,3)
    n=tuple(sum(t[i:i+4]) for i in range(0,16,4))
    return n+tuple(sum(w for w,bits in zip(t,BITS) if all(bits[i] for i in axes))
                   for k in range(1,1+order) for axes in combinations(range(4),k))


def targets(t):
    neither,c,m,both=t[4:8]
    return (m-c,m,c,both,neither)


def row(n,m,c,h):
    assert 0<=h<=min(m,c) and n-m-c+h>=0
    return (n-m-c+h,c-h,m-h,h)


def strata(a):
    """At each x equal to the gain count, return four row totals."""
    total,zero,one,ns=a
    lo=max(0,zero-ns[0],zero+one-total,one-ns[3])
    hi=min(ns[1],zero,ns[2]+zero+one-total,one)
    for x in range(lo,hi+1):
        yield (zero-x,x,total-zero-one+x,one-x)


def paired(t):
    """Return gain margins and feasible interval of their intersection plus a completion."""
    ns=tuple(sum(t[i:i+4]) for i in range(0,16,4))
    h=sum(t[3::4])
    def select(j):
        a=[t[i+j]+t[i+3] for i in range(0,16,4)]
        return list(strata((sum(a),a[0]+a[1],a[1]+a[3],ns)))
    left,right=select(2),select(1)
    for ms,cs in product(left,right):
        lo=tuple(max(0,m+c-n) for n,m,c in zip(ns,ms,cs))
        hi=tuple(min(m,c) for m,c in zip(ms,cs))
        a=max(lo[1],h-sum(hi)+hi[1])
        b=min(hi[1],h-sum(lo)+lo[1])
        if a>b:continue
        def complete(g,ms=ms,cs=cs,lo=lo,hi=hi):
            z=list(lo)
            z[1]=g
            need=h-sum(z)
            for j in (0,2,3):
                d=min(need,hi[j]-z[j])
                z[j]+=d
                need-=d
            assert need==0
            return tuple(v for r in zip(ns,ms,cs,z) for v in row(*r))
        yield ns[1],ms[1],cs[1],a,b,complete


def ordinary(t):
    n=tuple(sum(t[i:i+4]) for i in range(0,16,4))
    rest=sum(n)-n[1]
    def limits(j):
        total=sum(t[j::4])+sum(t[3::4])
        return total,max(0,total-rest),min(n[1],total)
    mt,ml,mh=limits(2)
    ct,cl,ch=limits(1)
    # Net is affine and each event count reaches both extremes at suitable corners.
    for x,y in product({ml,mh},{cl,ch}):
        def complete(g,x=x,y=y):
            M,C=mt-x,ct-y
            result=[]
            for i,k in enumerate(n):
                if i==1:
                    result.extend(row(k,x,y,g))
                else:
                    p,q=min(k,M),min(k,C)
                    M-=p
                    C-=q
                    result.extend(row(k,p,q,min(p,q)))
            assert M==C==0
            return tuple(result)
        yield n[1],x,y,max(0,x+y-n[1]),min(x,y),complete


def triples(t):
    plus=[i for i,b in enumerate(BITS) if sum(b)%2==0]
    neg=[i for i in range(16) if i not in plus]
    for amount in (-min(t[i] for i in plus),min(t[i] for i in neg)):
        u=tuple(x+(amount if i in plus else -amount) for i,x in enumerate(t))
        yield sum(u[4:8]),u[6]+u[7],u[5]+u[7],u[7],u[7],lambda _,u=u:u


def solve(t,order):
    given=margins(t,order)
    results={k:[[v,t],[v,t]] for k,v in zip(NAMES,targets(t))}
    for n,x,y,a,b,complete in (ordinary,paired,triples)[order-1](t):
        for z in {a,b}:
            for k,v in zip(NAMES,(x-y,x-z,y-z,z,n-x-y+z)):
                for j,sign in enumerate((-1,1)):
                    if sign*(v-results[k][j][0])>0:
                        results[k][j]=[v,complete(z)]
    # All extrema, including zero-width intervals, have a full primal certificate.
    for i,k in enumerate(NAMES):
        for v,w in results[k]:
            assert margins(w,order)==given and targets(w)[i]==v
    return results
