"""Two-request score tables under arbitrary joint laws with fixed role frequencies.

Rows identify suppliers, columns identify recipients, with a separate mean first grade.
All optimizations certify the exact recorded rational or binary64 numbers.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from itertools import combinations, permutations
from math import lcm
from pathlib import Path
import json
from .vote_audit import assignment


def rational(x):
    if type(x) not in (int,float,F,str):
        raise ValueError('expected real grades or rational strings')
    try:
        return F(x)
    except (ValueError,ZeroDivisionError,OverflowError) as exc:
        raise ValueError('nonfinite or malformed grade') from exc


def scale(table):
    n = len(table)
    if n < 2 or any(len(row) != n for row in table):
        raise ValueError('a square matrix of size at least two is required')
    # The diagonal is never sampled in the second role. It can be null in the input.
    z = [[rational(a) if i != j or a is not None else F() for j,a in enumerate(row)]
         for i,row in enumerate(table)]
    den = lcm(*(x.denominator for row in z for x in row))
    a = [[int(x*den) for x in row] for row in z]
    for i in range(n):
        a[i][i] = 0
    return a,den


def residuals(a):
    """Remove differences and sums of potentials. The diagonal is explicitly excluded."""
    n = len(a)
    ids = range(n)
    # Use a common integer denominator for both residuals relative to unscaled a.
    ds = 2*n*(n-1)*max(1,n-2)
    col = list(map(sum,zip(*a)))
    row = list(map(sum,a))
    u = [(r-c)*(ds//(2*n)) for r,c in zip(row,col,strict=True)]
    if n==2:
        v = [sum(row)*ds//4]*n
    else:
        total = sum(row)
        v = [((n-1)*(r+c)-total)*(ds//(2*(n-1)*(n-2))) for r,c in zip(row,col,strict=True)]
    skew = [[0]*n for _ in ids]
    sym = [[0]*n for _ in ids]
    for i,j in combinations(ids,2):
        skew[i][j] = (a[i][j]-a[j][i])*(ds//2)-u[i]+u[j]
        skew[j][i] = -skew[i][j]
        sym[i][j] = sym[j][i] = (a[i][j]+a[j][i])*(ds//2)-v[i]-v[j]
    assert all(sum(r)==0 for r in skew+sym)
    assert sum(skew[i][j]*sym[i][j] for i in ids for j in ids)==0
    full = [[skew[i][j]+sym[i][j] for j in ids] for i in ids]
    for i,j in permutations(ids,2):
        assert full[i][j]+u[i]-u[j]+v[i]+v[j] == ds*a[i][j]
    return ds,skew,sym,full


def proximity(r,den):
    """Largest chi-square radius with a nonnegative equality tilt in each direction."""
    n = len(r)
    values = [r[i][j] for i,j in permutations(range(n),2)]
    e = F(sum(v*v for v in values),n*(n-1))
    if not e:
        return dict(energy=F(),positive=None,negative=None)
    assert max(values)>0>min(values)
    for scale in (-min(values),-max(values)):
        # Density ratio relative to uniform off-diagonal mass.
        sign = 1 if scale>0 else -1
        w = [[abs(scale)+sign*r[i][j] if i!=j else 0 for j in range(n)] for i in range(n)]
        assert min(map(min,w))==0
        assert all(sum(row)==(n-1)*abs(scale) for row in [*w,*zip(*w)])
    return dict(energy=e/(den*den),positive=e/min(values)**2,negative=e/max(values)**2)


def projection(a,den):
    n = len(a)
    ds,u,v,r = residuals(a)
    items = {k:proximity(m,ds*den) for k,m in (('order',u),('pairs',v),('both',r))}
    x,y = items['order']['energy'],items['pairs']['energy']
    assert x+y == items['both']['energy']
    assert n>=3 or not x
    assert n>=4 or not y
    # These are mean SQUARED changes of the two-answer score, not standard errors.
    items['triangle'] = n*x/(3*(n-2)) if n>=3 else F()
    items['four'] = (n-1)*y/(4*(n-3)) if n>=4 else F()
    return items


def direct(a,den):
    """Exhaustive local changes on every triple and every pair of different pairings."""
    n = len(a)
    triples = squares = t = f = 0
    d = [[a[i][j]-a[j][i] for j in range(n)] for i in range(n)]
    s = [[a[i][j]+a[j][i] for j in range(n)] for i in range(n)]
    for i,j,k in combinations(range(n),3):
        t += (d[i][j]+d[j][k]+d[k][i])**2
        triples += 1
    for i,j,k,h in combinations(range(n),4):
        one,two,three = s[i][j]+s[k][h],s[i][k]+s[j][h],s[i][h]+s[j][k]
        f += (one-two)**2+(one-three)**2+(two-three)**2
        squares += 3
    return F(t,max(1,triples)*(6*den)**2),F(f,max(1,squares)*(8*den)**2)


def permute(a,den,sign):
    """Off-diagonal minimum (sign=-1) or maximum (+1), on a common integer scale."""
    assert sign in (1,-1)
    n = len(a)
    limit = 1+(2*n+1)*max(abs(v) for row in a for v in row)
    costs = [[limit if i==j else -sign*v for j,v in enumerate(row)] for i,row in enumerate(a)]
    score,p = assignment(costs)
    assert sorted(p)==list(range(n)) and all(i!=j for i,j in enumerate(p))
    assert -sign*score==sum(a[i][p[i]] for i in range(n))
    # Reconstruct independent dual potentials from the candidate permutation.
    price = [0]*n
    for _ in range(n):
        changed = False
        for i,j in enumerate(p):
            for t in range(n):
                if i==t:continue
                bound = price[j]+costs[i][t]-costs[i][j]
                if price[t]>bound:
                    price[t] = bound
                    changed = True
        if not changed:break
    assert not changed
    left = [costs[i][j]-price[j] for i,j in enumerate(p)]
    assert all(left[i]+price[j]<=costs[i][j] for i,j in permutations(range(n),2))
    assert score==sum(left)+sum(price)
    return dict(cross=F(-sign*score,n*den),assignment=p,left=left,right=price)


def circulation(a,den):
    """Accumulate positive residual cycles until vertex prices certify the global endpoint."""
    n = len(a)
    nodes = range(n)
    w = [[a[i][j]-a[j][i] for j in nodes] for i in nodes]
    x = [[0]*n for i in nodes]
    score = steps = 0
    while True:
        price = [0]*n
        pred = [None]*n
        for _ in nodes:
            last = None
            for i,j in permutations(nodes,2):
                if x[i][j] < 1 and price[j] < price[i]+w[i][j]:
                    pred[j] = i
                    price[j] = price[i]+w[i][j]
                    last = j
            if last is None:break
        if last is None:break
        root = last
        for _ in nodes:
            root = pred[root]
            assert root is not None
        edges = []
        j = root
        while True:
            edges.append((pred[j],j))
            j = pred[j]
            if j==root:break
            assert len(edges)<n
        gain = sum(w[i][j] for i,j in edges)
        size = min(1-x[i][j] for i,j in edges)
        assert gain>0 and size in (1,2)
        score += gain*size
        steps += 1
        for i,j in edges:
            x[i][j] += size
            x[j][i] -= size
    assert all(sum(row)==0 for row in x)
    dual = earned = 0
    for i,j in combinations(nodes,2):
        assert x[i][j] in (-1,0,1) and x[i][j]==-x[j][i]
        adjusted = w[i][j]+price[i]-price[j]
        assert x[i][j]*adjusted==abs(adjusted)
        dual += abs(adjusted)
        earned += x[i][j]*w[i][j]
    assert dual==earned==score
    return dict(difference=F(score,n*(n-1)*den),direction=x,price=price,augmentations=steps)

def check_matrix(p):
    n = len(p)
    assert n>=2 and all(len(row)==n for row in p)
    assert all(p[i][i]==0 and min(p[i])>=0 for i in range(n))
    assert all(sum(row)*n==1 for row in [*p,*zip(*p)])
    return p


def laws(record):
    """Return probability matrices and verify role and unordered pair invariance."""
    n = record['n']
    N = n*(n-1)
    x = record['reverse']['direction']
    def by_edge(f):
        return check_matrix([[f(i,j) if i!=j else F() for j in range(n)] for i in range(n)])
    def assignment_of(key):
        perm = record[key]['assignment']
        return by_edge(lambda i,j:F(int(perm[i]==j),n))
    out = {'Min':assignment_of('min'),'Low':by_edge(lambda i,j:F(1-x[i][j],N)),
           'Uniform':by_edge(lambda i,j:F(1,N)),'High':by_edge(lambda i,j:F(1+x[i][j],N)),
           'Max':assignment_of('max')}
    for i,j in permutations(range(n),2):
        assert out['High'][i][j]==out['Low'][j][i]
        assert out['High'][i][j]+out['High'][j][i]==F(2,N)
    return out


def analyze(table, own, *, enumerate_local=True):
    """Input grades can be numeric or exact fractions. Own is the vector of first grades."""
    a,den = scale(table)
    n = len(a)
    if len(own)!=n:
        raise ValueError('one own grade per supplier is required')
    c = sum(map(rational,own),F())/n
    summary = projection(a,den)
    if enumerate_local:
        assert direct(a,den)==(summary['triangle'],summary['four'])
    record = dict(n=n,denominator=den,C=c,projection=summary,
                  min=permute(a,den,-1),max=permute(a,den,1),reverse=circulation(a,den))
    p = laws(record)
    second = {label:sum((matrix[i][j]*a[i][j] for i,j in permutations(range(n),2)),F())/den
              for label,matrix in p.items()}
    levels = {k:(c+v)/2 for k,v in second.items()}
    assert list(levels.values())==sorted(levels.values())
    assert second['Uniform']==F(sum(map(sum,a)),den*n*(n-1))
    assert second['Min']==record['min']['cross'] and second['Max']==record['max']['cross']
    assert levels['High']-levels['Low']==record['reverse']['difference']
    assert levels['High']+levels['Low']==2*levels['Uniform']
    assert (levels['High']!=levels['Low'])==bool(summary['triangle'])
    assert (levels['Max']!=levels['Min'])==bool(summary['four'] or summary['triangle'])
    if n<=4:
        cross = [F(sum(a[i][j] for i,j in enumerate(seq)),n*den)
                 for seq in permutations(range(n)) if all(i!=j for i,j in enumerate(seq))]
        assert len(cross)=={2:1,3:2,4:9}[n] and [min(cross),max(cross)]==[second['Min'],second['Max']]
    for name,matrix in p.items():
        chi = n*(n-1)*sum(t*t for row in matrix for t in row)-1
        d = levels[name]-levels['Uniform']
        assert 4*d*d<=chi*summary['both']['energy']
        if name in ('Low','High'):
            assert 4*d*d<=chi*summary['order']['energy']
    return {**record,'second':second,'levels':levels}


def binary(labels, own, other):
    """Check the within-choice invariance condition on a single display and fixed page menu."""
    n = len(labels)
    if not (n>=2 and len(own)==len(other)==n and set(labels)<={0,1}):
        raise ValueError('two-slot input shape')
    g = [[own[j] if labels[i]==labels[j] else other[j] for j in range(n)] for i in range(n)]
    a,den = scale(g)
    skew = projection(a,den)['order']['energy']
    diff = [rational(x)-rational(y) for x,y in zip(own,other,strict=True)]
    invariant = len(set(labels))==1 or all(len({diff[j] for j in range(n) if labels[j]==t})==1
                                            for t in set(labels))
    assert invariant==(skew==0)
    return invariant


def serial(x):
    if isinstance(x,F):
        return str(x)
    raise TypeError(type(x))


def main():
    if not __debug__:
        raise RuntimeError('keep checks enabled')
    p = ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    x = json.loads(args.input.read_bytes())
    if set(x)!={'own','table'}:
        raise ValueError('provide own and table')
    data = analyze(x['table'],x['own'])
    text = json.dumps(data,default=serial,indent=2,allow_nan=False)
    if args.out:
        with args.out.open('x') as f:f.write(text+'\n')
    else:print(text)


if __name__=='__main__':
    main()
