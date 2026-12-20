"""Exact finite checks of a static scalar head at four measured widths.

All lists and probes below are mathematical examples. No trained checkpoint,
image or question is required. Run with --sweeps for an exhaustive width check.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from itertools import accumulate, product
import json
from math import gcd

from .curves import Head, splits


def size(h):
    if type(h) is not int or h < 1:
        raise ValueError('the grid unit h must be a positive integer')
    return 32*h


def layout(h, j):
    """Use the native total. Keys remain in their original source order."""
    n = size(h)
    if type(j) is not int or not 1 <= j <= 4:
        raise ValueError('width index must be 1, 2, 3 or 4')
    k = j*n//4
    assert k == 8*j*h
    a, b = k//2, 7*k//8
    return dict(B=(a,k-a,F(1),F(1)), M=(a,k-a,F(7,4),F(1,4)),
                C=(b,k-b,F(4,7),F(4)), O=(b,k-b,F(1),F(1)))


def baseline(h):
    n = size(h)
    for k in range(n//4, n+1, n//4):
        yield from splits(k)
    yield n,n


def additional(h):
    size(h)
    return [(r*h,(15-r)*h) for r in range(4,8)]


def witness(h, task, bits):
    """Two sets of bounded values. One bit determines C's grade at each width."""
    n = size(h)
    if task not in (0,1) or len(bits) != 4 or not set(bits) <= {0,1}:
        raise ValueError('expected an example id and four bits')
    p, q = [(20,-28), (1,-9)][task]
    knots = [0]*9
    for j, bit in enumerate(bits, 1):
        knots[(7*j)%8] = -14*j*h*bit

    def t(i):
        block, local = divmod(i % (8*h),h)
        return F((h-local)*knots[block]+local*knots[block+1],h)

    x = tuple((p+t(i)-t(i-1))/100 for i in range(1,n+1))
    y = tuple((q-t(-k)+t(1-k))/100 for k in range(1,n+1))
    return x,y


def fast(head, values):
    """Use exact rational cumulative numerators and the known normalizer."""
    def prefix(seq, weights):
        return tuple(accumulate((a*b for a,b in zip(seq,weights,strict=True)), initial=F(0)))
    u = prefix(values[0], head.left)
    v = prefix(values[1], head.right)

    def output(i,k,alpha=F(1),beta=F(1)):
        return (head.extra_sum+alpha*u[i]+beta*v[k])/head.denominator(i,k,alpha,beta)
    return output


def grades(h):
    n = size(h)
    head = Head([1]*n,[1]*n)
    expected = list(baseline(h))
    signs = {}
    bound = F(0)
    for task, (p,q) in enumerate([(20,-28), (1,-9)]):
        signatures = {}
        for bits in product((0,1),repeat=4):
            values = witness(h,task,bits)
            bound = max(bound,max(map(abs,values[0]+values[1])))
            assert bound <= F(84,100)
            output = fast(head,values)
            for i,k in expected:
                assert output(i,k) == F(p*i+q*k,100*(i+k))
            responses = []
            for j in range(1,5):
                observed = {}
                factor = F(4,j)
                for arm, setting in layout(h,j).items():
                    i,k,a,b = setting
                    value = output(*setting)
                    assert value == output(i,k,a*factor,b*factor)
                    assert value == head.forward(values,*setting)
                    observed[arm] = value
                assert observed['B']==F(-4,100)
                assert observed['O']==(F(14,100) if task==0 else F(-1,400))
                assert observed['C']==F(-4+6*bits[j-1],100)
                assert (observed['M']>0) == (task==0)
                responses.append(int(observed['M']>0)-int(observed['C']>0))
            signatures[bits] = responses
        signs[task] = signatures
    paths = {tuple(x+y for x,y in zip(a,b,strict=True))
             for a,b in product(signs[0].values(),signs[1].values())}
    assert paths == set(product((-1,0,1),repeat=4))
    return dict(transcript_per_example=len(expected), bounded_lists_per_example=16,
                configurations=16*16, distinct_paths=len(paths), max_absolute_value=str(bound))


def forms(fit,h):
    """Each row is the coefficient vector of M minus C on the free component offsets."""
    rows=[]
    for j in range(1,5):
        m,c = [fit.output(*layout(h,j)[k])[1] for k in ('M','C')]
        rows.append({k:m.get(k,0)-c.get(k,0) for k in set(m)|set(c) if m.get(k,0)!=c.get(k,0)})
    return rows


def rank(rows):
    basis={}
    for row in rows:
        work=dict(row)
        while work:
            key=min(work)
            if key not in basis:
                basis[key]={k:v/work[key] for k,v in work.items()}
                break
            pivot=work[key]
            for k,v in basis[key].items():
                a=work.get(k,0)-pivot*v
                if a:
                    work[k]=a
                else:
                    work.pop(k,None)
    return len(basis)


def recovery(h,sweeps=False):
    """An independent graph fit with unequal positive weights and a nonvisual term."""
    n = size(h)
    head = Head([(i%7)+1 for i in range(n)],[(j%11)+1 for j in range(n)],5,3)
    values = (tuple(F(i%19-9,11) for i in range(n)),
              tuple(F(j%13-6,7) for j in range(n)))
    output = fast(head,values)
    def readings(pairs):
        return [(i,k,output(i,k)) for i,k in pairs]
    original = readings(baseline(h))
    fit = head.fit(original)
    assert fit.free == 8*h-1 and rank(forms(fit,h))==4
    probes = additional(h)
    dimensions=[]
    for d in range(5):
        trial = head.fit(original+readings(probes[:d]))
        dimensions.append(rank(forms(trial,h)))
    assert dimensions == [4,3,2,1,0]
    for j in range(1,5):
        for arm in ('M','C'):
            setting = layout(h,j)[arm]
            intercept,terms = trial.output(*setting)
            assert not terms and intercept == head.forward(values,*setting)
    data=dict(free=fit.free, probes=probes, ranks=dimensions)
    if sweeps:
        resolved=[]
        failed=[]
        for s in range(8*h-1,n+1):
            alt = head.fit(original+readings(splits(s)))
            resolves=all(not row for row in forms(alt,h))
            g=gcd(s,8*h)
            assert alt.free == g-1
            assert resolves == (h%g==0),s
            (resolved if resolves else failed).append(s)
        data.update(identified=resolved,unresolved=failed)
    return data


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions to verify the construction')
    p=ArgumentParser(description=__doc__)
    p.add_argument('--step',type=int,default=12)
    p.add_argument('--sweeps',action='store_true')
    args=p.parse_args()
    report=dict(h=args.step,N=size(args.step),binary=grades(args.step),
                scalar=recovery(args.step,args.sweeps))
    print(json.dumps(report,indent=2))
