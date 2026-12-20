"""Transpose two-request laws while preserving ordered counts of preview types.

The graph has vertices 0,1 from one source and 2,3 from the other source.
Only this constructed, two-display experiment uses the two-dimensional reductions.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations,permutations
from typing import NamedTuple
from . import order_inputs as data, order_effects as check, order_scores as score

V = range(4)
EDGES = tuple(combinations(V,2))
CELLS = data.menus.CELLS
RIVALS = ('Short','B576','Widen')
KNOTS = (F(0),F(1,3),F(1,2),F(1))
SIDES = tuple((c,sign) for c in CELLS for sign in (1,-1))
ZERO = F()
mean = score.mean


def dot(x,y):
    return sum((a*b for a,b in zip(x,y,strict=True)),ZERO)


def direction(t):
    """Two linear coordinates for each case, using one payoff-equivalent completion."""
    first,second = (0,1),(2,3)
    assert len(t)==4 and not set(t[:2])&set(t[2:])
    if t[0]!=t[1]:first,second = second,first
    u,v = first
    w,h = second
    code = int(t[u]==t[v])+int(t[w]==t[h])
    def make(a,b):
        z = [[ZERO]*4 for _ in V]
        def put(i,j,value):
            z[i][j],z[j][i] = value,-value
        if code==1:
            put(u,v,-a-b)
            put(u,w,a)
            put(v,w,-a)
            put(u,h,b)
            put(v,h,-b)
        if code==2:
            put(u,v,a)
            put(w,h,b)
            put(u,w,(b-a)/2)
            put(u,h,(-b-a)/2)
            put(v,w,(b+a)/2)
            put(v,h,(a-b)/2)
        assert all(sum(row)==0 for row in z)
        return tuple(z[i][j] for i,j in EDGES)
    return code,make(F(1),ZERO),make(ZERO,F(1))


@lru_cache(None)
def inequalities(code):
    """Rows (a,b,c,d) mean a*x + b*y <= c + d*p."""
    if code==0:
        rows = [(1,0,0,0),(0,1,0,0)]
    elif code==1:
        rows = [(1,0,F(1,4),-F(1,4)),(0,1,F(1,4),-F(1,4)),(1,1,0,F(1,2))]
    elif code==2:
        rows = [(1,0,0,F(1,2)),(0,1,0,F(1,2)),(1,1,F(1,2),-F(1,2)),(1,-1,F(1,2),-F(1,2))]
    else:raise ValueError('unknown pattern')
    return tuple((F(s*a),F(s*b),F(c),F(d)) for a,b,c,d in rows for s in (-1,1))


def feasible(code,p,x,y):
    return 0<=p<=1 and all(a*x+b*y<=c+d*p for a,b,c,d in inequalities(code))


@lru_cache(maxsize=2048)
def vertices(code,p):
    assert type(p) is F and 0<=p<=1
    result = set()
    for left,right in combinations(inequalities(code),2):
        a,b,c,d = left
        u,v,w,z = right
        det = a*v-b*u
        if not det:continue
        l,r = c+d*p,w+z*p
        x,y = (l*v-b*r)/det,(a*r-u*l)/det
        if feasible(code,p,x,y):result.add((x,y))
    assert result and all((-x,-y) in result for x,y in result)
    return tuple(sorted(result))


def q(p,i,j):
    return p/2 if i//2==j//2 else (1-p)/4


class Line(NamedTuple):
    intercept:F
    slope:F
    x:F
    y:F
    control:dict

    def level(self,p):
        return self.intercept+self.slope*p

    def change(self,x,y):
        return self.x*x+self.y*y


class Unit(NamedTuple):
    types:tuple
    code:int
    a:tuple
    b:tuple
    cases:dict
    lines:dict


def couple(unit,p,x,y):
    code,t = unit.code,unit.types
    assert all(type(r) is F for r in (p,x,y)) and feasible(code,p,x,y)
    xy = [[ZERO]*4 for _ in V]
    for (i,j),a,b in zip(EDGES,unit.a,unit.b,strict=True):
        z = a*x+b*y
        xy[i][j] = (q(p,i,j)+z)/2
        xy[j][i] = (q(p,i,j)-z)/2
    yx = list(map(list,zip(*xy)))
    def counts(m):
        out = Counter()
        for i,j in permutations(V,2):
            assert m[i][j]+m[j][i]==q(p,i,j)
            out[t[i],t[j]] += m[i][j]
        return out
    assert counts(xy)==counts(yx)
    return dict(X=check.check_matrix(xy),Y=check.check_matrix(yx))


def make_line(case,t,a,b):
    assert case.n==4 and len(case.displays)==2 and case.mass==1 and case.controls==RIVALS
    g = case.table
    for i,j in combinations(V,2):
        if t[i]==t[j]:
            assert all(view.cross[i]==view.cross[j] for view in case.displays)
    # Any remaining checkerboard component in the two-repeat pattern has zero payoff.
    s = [g[i][j]+g[j][i] for i,j in EDGES]
    d = [g[i][j]-g[j][i] for i,j in EDGES]
    def center(p):
        return case.C/2 + dot(s,[q(p,i,j) for i,j in EDGES])/4
    def fixed(key):
        return mean(sum(r*c.grade for r,c in terms) for v in case.displays for terms in v.controls[key])
    return Line(center(ZERO),center(F(1))-center(ZERO),dot(a,d)/4,dot(b,d)/4,
                {k:fixed(k) for k in RIVALS})


def read(root=data.DATA):
    views,_ = data.source.read('window',root)
    cases = data.blocks('window',root)
    book = []
    assert tuple(cases)==CELLS
    for j,pair in enumerate(zip(views[::2],views[1::2],strict=True)):
        for k,v in enumerate(pair):
            assert v['gallery']==2*j+k and [x['targets'] for x in v['questions']]==[[k],[k],[1-k],[1-k]]
        t = tuple((i//2,*(v['questions'][i][s] for v in pair for s in ('large','small'))) for i in V)
        code,a,b = direction(t)
        row = {c:cases[c][j] for c in CELLS}
        assert all(r.ids==[2*j,2*j+1] and r.group==j for r in row.values())
        book.append(Unit(t,code,a,b,row,{c:make_line(v,t,a,b) for c,v in row.items()}))
    assert len(book)==119
    return book


def argmax(code,p,a,b):
    # Zero movement when the objective is identically zero on the feasible polygon.
    best = ZERO,ZERO,ZERO
    for x,y in vertices(code,p):
        value = a*x+b*y
        if value>best[0]:best = value,x,y
    return best


def objective(unit,c,p):
    l = unit.lines[c]
    shift,x,y = argmax(unit.code,p,l.x,l.y)
    return l.level(p),shift,(p,x,y)


def profile(book,c,p):
    pairs = [objective(unit,c,p) for unit in book]
    m,b = [mean(r[i] for r in pairs) for i in (0,1)]
    return dict(center=m,half=b,high=m+b,low=m-b),[r[2] for r in pairs]


def roots(a,b,x,y):
    if x*y<0:yield (a*y-b*x)/(y-x)


def crossings(points,control):
    """Intersect two strict affine inequalities on each piece. Coalesce across positive knots."""
    z = []
    for a,b in zip(KNOTS[:-1],KNOTS[1:],strict=True):
        x,y = points[a],points[b]
        left1,right1 = x['high']-control,y['high']-control
        left2,right2 = control-x['low'],control-y['low']
        split = sorted({a,b,*roots(a,b,left1,right1),*roots(a,b,left2,right2)})
        def open_at(p):
            return min((b-p)*left1+(p-a)*right1,(b-p)*left2+(p-a)*right2)>0
        for u,v in zip(split[:-1],split[1:],strict=True):
            if not open_at((u+v)/2):continue
            l,r = open_at(u),open_at(v)
            if z and z[-1][1]==u and l and z[-1][3]:
                u,_,l,_ = z.pop()
            z.append((u,v,l,r))
    return z


def diagnostics(unit,laws):
    """Fixed selector-only summaries. No route uses the targets or reader outcomes."""
    result = {}
    for key,matrix in laws.items():
        item = Counter()
        for i,j in permutations(V,2):
            u,v = unit.types[i],unit.types[j]
            for order in (0,1):
                supplier,other = u[1+2*order],v[1+2*order]
                here,there = u[2+2*order],v[2+2*order]
                x,y = u[0]^order,v[0]^order
                changes = dict(H=x==y,long_agree=supplier==other,short_agree=here==there,
                               first_hit=supplier==x,second_hit=supplier==y,
                               short_hit=here==x,first_equals_short=supplier==here,second_equals_short=supplier==there)
                for k,test in changes.items():item[k] += matrix[i][j]*test/2
        item['hit'] = (item['first_hit']+item['second_hit'])/2
        item['equals_short'] = (item['first_equals_short']+item['second_equals_short'])/2
        result[key] = item
    assert result['X']==result['Y']
    return result['X']


def replay(book,path,cells=CELLS):
    """Score a fixed pair of opposite orientations, cancelling aliases before freeing grades."""
    data = {c:[] for c in cells}
    delta = Counter()
    stock = []
    counts = Counter()
    for unit,coordinates in zip(book,path,strict=True):
        p,x,y = coordinates
        l = couple(unit,p,x,y)
        measures = diagnostics(unit,l)
        assert measures['H']==p
        stock.append(measures)
        counts[p] += 1
        step = sum(abs(a-b) for row,rev in zip(*l.values(),strict=True) for a,b in zip(row,rev,strict=True))/2
        delta['joint_tv'] += step
        delta['cases_moving'] += int(step>0)
        for c in cells:
            v = unit.lines[c]
            raw,shifts = score.detail(unit.cases[c],l,[('X','Y')])
            m,d = v.level(p),v.change(x,y)
            assert m+d==raw['X']['score'] and m-d==raw['Y']['score']
            assert all(v.control[k]==raw[k]['score'] for k in RIVALS)
            data[c].append((raw,shifts))
    result = {}
    for c,items in data.items():
        levels = {k:score.combine([row[k] for row,_ in items],[1]*len(items)) for k in items[0][0]}
        shifts = {k:score.combine([row[k] for _,row in items],[1]*len(items)) for k in items[0][1]}
        strict = {}
        for rival in RIVALS:
            top = shifts['X-'+rival]
            bottom = score.symmetric_bounds(shifts['Y-'+rival])
            assert top['difference']+bottom['difference']==shifts['X-Y']['difference']
            strict[rival] = dict(X_above=top,K_above=bottom,
                                 margin=min(top['difference'],bottom['difference']),
                                 first=min(top['first_min'],bottom['first_min']),
                                 any_tie=min(top['any_min'],bottom['any_min']))
        result[c] = dict(levels=levels,shift=shifts['X-Y'],crossings=strict)
    exposure = score.combine(stock,[1]*len(book))
    return dict(exposure=exposure,mean_p=mean(v[0] for v in path),p_counts=sorted(counts.items()),
                joint_tv=delta['joint_tv']/len(book),cases_moving=delta['cases_moving'],cells=result)


def single(book,c):
    controls = {k:mean(t.lines[c].control[k] for t in book) for k in RIVALS}
    frame = {p:profile(book,c,p)[0] for p in KNOTS}
    ledger = {}
    def witness(p):
        point,path = profile(book,c,p)
        if p not in ledger:
            value = replay(book,path,[c])
            levels = value['cells'][c]['levels']
            assert levels['X']['score']==point['high'] and levels['Y']['score']==point['low']
            ledger[p] = value
        return ledger[p]
    fixed = witness(F(1,3))
    sets = {}
    for label,target in controls.items():
        components = []
        for a,b,l,r in crossings(frame,target):
            p = (a+b)/2
            row = witness(p)
            assert row['cells'][c]['crossings'][label]['margin']>0
            for t,closed in ((a,l),(b,r)):
                v = profile(book,c,t)[0]
                best = min(v['high']-target,target-v['low'])
                if closed:assert best>0 and t in (0,1)
                else:assert not best
            components.append(dict(left=a,right=b,left_closed=l,right_closed=r,witness=row))
        sets[label] = components
    return dict(control=controls,knots=[dict(p=k,**v) for k,v in frame.items()],uniform=fixed,sets=sets)


def linform(unit,c,sign):
    """Constant, rate, first coordinate, second coordinate for one Short margin."""
    t = unit.lines[c]
    return (t.intercept-t.control['Short'])*sign,t.slope*sign,t.x,t.y


def priced(book,weights,common):
    """Any nonnegative mixture of inequalities upper-bounds their minimum."""
    assert len(weights)==len(SIDES) and min(weights)>=0 and sum(weights)==1
    tables = []
    for unit in book:
        r,d,a,b = map(lambda column:dot(weights,column),zip(*(linform(unit,*row) for row in SIDES)))
        tables.append([r+p*d+argmax(unit.code,p,a,b)[0] for p in KNOTS])
    rows = [mean(row) for row in zip(*tables)]
    upper = max(rows) if common else mean(max(row) for row in tables)
    return upper,rows


def verify(book,proposal,common):
    assert type(common) is bool
    assert proposal['kind']==('common' if common else 'case')
    assert proposal['order']==[list(s) for s in SIDES]
    weights = list(map(F,proposal['prices']))
    path = [tuple(map(F,t)) for t in proposal['actions']]
    if common:assert len({v[0] for v in path})==1
    found = replay(book,path)
    margins = []
    for c,sign in SIDES:
        k = 'X_above' if sign==1 else 'K_above'
        value = found['cells'][c]['crossings']['Short'][k]['difference']
        assert value==mean(dot(linform(unit,c,sign),(F(1),*t)) for unit,t in zip(book,path,strict=True))
        margins.append(value)
    low = min(margins)
    upper,prices = priced(book,weights,common)
    assert low<=dot(weights,margins)<=upper and upper-low<F(1,10**6)
    verdict = 'feasible' if low>0 else 'impossible' if upper<=0 else 'unresolved'
    return dict(witness=found,lower=low,upper=upper,gap=upper-low,verdict=verdict,common_knots=prices,
                prices=weights,first=min(row['crossings']['Short']['first'] for row in found['cells'].values()),
                any_tie=min(row['crossings']['Short']['any_tie'] for row in found['cells'].values()))


def study(book,proposals):
    assert set(proposals)=={'common','case'}
    return dict(counts={str(k):sum(t.code==k for t in book) for k in range(3)},
                profiles={c:single(book,c) for c in CELLS},
                joint={k:verify(book,p,k=='common') for k,p in proposals.items()})
