"""Exact scalar attention examples and identifiability with two fixed priority lists.

An observation contains the two prefix lengths and a real-valued head output.
Keys and the query are fixed. All source partition sums are known. This is a
measurement model. A generated word is not a real-valued head output.
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import accumulate


def _prefix(values):
    return tuple(accumulate((F(v) for v in values), initial=F(0)))


def _diff(prefix):
    return tuple(y-x for x,y in zip(prefix,prefix[1:]))


def example(width=4, slope=2, intercept=-5):
    """Construct two pairs of value sequences with a common diagonal."""
    if type(width) is not int or width < 2:
        raise ValueError('need an integer width of at least two')
    a,b = F(slope), F(intercept)
    if a == 0:
        raise ValueError('choose a nonconstant affine curve')
    f = lambda x: a*x+b
    first = ((f(width),)*width, (f(0),)*width)
    u = [k*f(k) for k in range(width+1)]
    v = [k*f(width-k) for k in range(width+1)]
    return first, (_diff(u),_diff(v))


class Head:
    """Static head with known positive exponentiated logits and known extra terms."""
    def __init__(self, left, right, extra_mass=0, extra_sum=0):
        self.left = tuple(map(F, left))
        self.right = tuple(map(F, right))
        self.extra_mass, self.extra_sum = F(extra_mass), F(extra_sum)
        if (not self.left or not self.right or min(self.left + self.right) <= 0
                or self.extra_mass < 0 or self.extra_mass == 0 and self.extra_sum):
            raise ValueError('invalid reference weights or extra terms')
        self.sum_a, self.sum_b = _prefix(self.left), _prefix(self.right)

    def denominator(self, i, j, alpha=1, beta=1):
        if not (type(i) is type(j) is int and 0<=i<=len(self.left)
                and 0<=j<=len(self.right) and i+j>0):
            raise ValueError('invalid physical lengths')
        if min(alpha,beta) <= 0:
            raise ValueError('positive multipliers required')
        return self.extra_mass + F(alpha)*self.sum_a[i] + F(beta)*self.sum_b[j]

    def forward(self, values, i, j, alpha=1, beta=1):
        den = self.denominator(i,j,alpha,beta)
        a,b = values
        if len(a)!=len(self.left) or len(b)!=len(self.right):
            raise ValueError('one value per position required')
        def weighted(weights,seq,k):
            return sum(weights[t]*F(seq[t]) for t in range(k))
        return (self.extra_sum + F(alpha)*weighted(self.left,a,i)
                + F(beta)*weighted(self.right,b,j))/den

    def fit(self, observations):
        return Fit(self,observations)


class Fit:
    """All real solutions represented by one offset per unanchored component."""
    def __init__(self, head, observations):
        self.head = head
        links = defaultdict(list)
        self.edges = set()
        # Store left cumulative sums and NEGATED right cumulative sums.
        for i,j,value in observations:
            total = head.denominator(i,j)*F(value) - head.extra_sum
            a,b = ('A',i),('B',j)
            links[a].append((b,-total))
            links[b].append((a, total))
            self.edges.add((i,j))
        self.base, self.component = {}, {}
        vertices = [(s,x) for s,w in (('A',head.left),('B',head.right))
                    for x in range(len(w)+1)]
        self.free = 0
        # Start anchored components first. In a free component choose zero
        # at its first vertex to construct a particular solution.
        for root in sorted(vertices,key=lambda p:p[1]):
            if root in self.base:
                continue
            idx = self.free if root[1] else None
            self.free += int(idx is not None)
            self.base[root],self.component[root] = F(0),idx
            todo = [root]
            while todo:
                node = todo.pop()
                for neighbor,change in links[node]:
                    v = self.base[node] + change
                    if (not neighbor[1] and v) or self.base.get(neighbor,v)!=v:
                        raise ValueError('inconsistent observations')
                    if neighbor not in self.base:
                        self.base[neighbor] = v
                        self.component[neighbor] = idx
                        todo.append(neighbor)

    def values(self, offsets=None):
        """Return compatible value lists for arbitrary choices of the free offsets."""
        offsets = (F(0),)*self.free if offsets is None else tuple(map(F,offsets))
        if len(offsets)!=self.free:
            raise ValueError('supply one offset per free component')
        def one(source,w,sign):
            def potential(vertex):
                k = self.component[vertex]
                return sign*(self.base[vertex] + (0 if k is None else offsets[k]))
            prefix = tuple(potential((source,i)) for i in range(len(w)+1))
            return tuple(y/z for y,z in zip(_diff(prefix),w))
        return one('A',self.head.left,1),one('B',self.head.right,-1)

    def output(self, i, j, alpha=1, beta=1):
        """Return intercept and nonzero coefficients on offsets for the target.

        An empty coefficient dictionary means exact identification. A nonempty
        dictionary gives a way of changing the target without changing any
        observed output. Any target edge is allowed here.
        """
        den = self.head.denominator(i,j,alpha,beta)
        intercept = self.head.extra_sum / den
        terms = defaultdict(F)
        for node,scale in ((('A',i),F(alpha)),(('B',j),-F(beta))):
            intercept += scale*self.base[node]/den
            if self.component[node] is not None:
                terms[self.component[node]] += scale/den
        return intercept, {k:t for k,t in terms.items() if t}


def splits(size):
    for i in range(size+1):
        yield i,size-i


def main():
    head = Head([1]*4,[1]*4)
    weight,positions = example()
    print('Retained A, nominal A, output I, output II')
    for k,m in [(i,i) for i in range(5)]+[(2,3),(3,2)]:
        a,b = (F(m,k), F(4-m,4-k)) if 0<k<4 else (1,1)
        print(k,m,head.forward(weight,k,4-k,a,b),head.forward(positions,k,4-k,a,b))
    for totals in [(4,), (4,3)]:
        observations = [(i,j,head.forward(weight,i,j)) for k in totals for i,j in splits(k)]
        fit = head.fit(observations)
        print('Observed budgets', totals, 'free offsets', fit.free)

if __name__=='__main__':
    main()
