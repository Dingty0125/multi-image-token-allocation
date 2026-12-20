"""Session scores and exact perturbation bounds after combining all physical aliases."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from math import sqrt
from . import order_effects as theory

HALF = F(1,2)
BOUNDS = ('first_min','first_max','any_min','any_max')
CORNERS = ('Min','Low','Uniform','High','Max')
PAIRS = (('High','Low'),('Max','Min'),('High','Uniform'),('Low','Uniform'),
         ('Max','Uniform'),('Min','Uniform'))
COSTS = ('select_visual','read_visual','visual','rankings','selector_text','reader_text',
         'selector_headers','reader_headers','positions')


def mean(xs):
    z = list(xs)
    return sum(z,F())/len(z)


@dataclass(frozen=True)
class Call:
    key: str
    grade: F
    page: int
    generated: int
    first: bool
    any_tie: bool

    def __post_init__(self):
        assert type(self.grade) is F and 0<=self.grade<=1
        assert self.key and (not self.first or self.any_tie)
        assert type(self.generated) is int and self.generated>=0


def charge(s,r,k,selector,prompt,hs,hr,positions):
    """For one two-request session. Positions counts newly executed selection rows."""
    out = dict(zip(COSTS,map(F,(s,r,s+r,k,selector,prompt,hs,hr,positions)),strict=True))
    assert min(out.values())>=0 and selector>=hs and prompt>=hr
    return out


@dataclass
class Execution:
    n: int
    cross: list   # supplier then recipient, diagonal contains the matching own call
    controls: dict  # fixed method -> recipient -> [(probability, call)]
    prices: dict
    uniform: list|None

    def __post_init__(self):
        n = self.n
        assert n>=2 and len(self.cross)==n and all(len(row)==n for row in self.cross)
        assert set(self.prices)=={'Shared',*self.controls}
        seen = {}
        def one(j,x):
            assert isinstance(x,Call) and seen.setdefault((j,x.key),x)==x
        for row in self.cross:
            for j,call in enumerate(row):one(j,call)
        for fixed in self.controls.values():
            assert len(fixed)==n
            for j,terms in enumerate(fixed):
                assert sum(t for t,_ in terms)==1 and all(isinstance(t,F) and t>=0 for t,_ in terms)
                for _,x in terms:one(j,x)
        if self.uniform is not None:
            assert len(self.uniform)==n
            for j,row in enumerate(self.uniform):
                assert row and all(c.page==i for i,c in enumerate(row))
                for call in row:one(j,call)


@dataclass
class Case:
    group: int
    ids: list
    mass: F
    displays: list

    def __post_init__(self):
        self.n = self.displays[0].n
        assert len(self.displays)==len(self.ids) in (1,2) and len(set(self.ids))==len(self.ids)
        assert len(self.ids)==1 or self.n==4
        self.controls = tuple(self.displays[0].controls)
        assert self.mass>0 and all(v.n==self.n and tuple(v.controls)==self.controls for v in self.displays)
        self.table = [[mean(v.cross[i][j].grade for v in self.displays)
                       for j in range(self.n)] for i in range(self.n)]
        self.C = mean(self.table[i][i] for i in range(self.n))
        assert len({v.uniform is None for v in self.displays})==1
        self.Z = None if self.displays[0].uniform is None else mean(
            mean(c.grade for c in row) for view in self.displays for row in view.uniform)


def merge(terms):
    out = Counter()
    for w,k in terms:
        if not w:continue
        assert w>=0 and type(w) is F
        out[k] += w
    assert out and sum(out.values())==1
    return out


def distributions(case,laws):
    """Condition each request on appearing, in either role. Keys denote actual calls."""
    n = case.n
    for law in laws.values():
        theory.check_matrix(law)
        assert len(law)==n
    assert not set(case.controls)&set(laws)
    out = {k:[] for k in (*laws,*case.controls)}
    for view in case.displays:
        for j in range(n):
            for k,p in laws.items():
                terms = [(HALF,view.cross[j][j])]
                terms.extend((n*HALF*p[i][j],view.cross[i][j]) for i in range(n) if i!=j)
                out[k].append(merge(terms))
            for k,v in view.controls.items():out[k].append(merge(v[j]))
    return out


def moments(x):
    return dict(score=mean(sum(p*t.grade for t,p in row.items()) for row in x),
                generated=2*mean(sum(p*t.generated for t,p in row.items()) for row in x))


def differences(x,y,shared=True):
    """Each entry is one ordered display and recipient. Reuse a grade within that entry."""
    total = Counter()
    for r,s in zip(x,y,strict=True):
        signed = Counter(r)
        signed.subtract(s)
        assert sum(signed.values())==0
        by_page = Counter()
        value = F()
        end = [F()]*4
        for c,p in signed.items():
            if not p:continue
            by_page[c.page] += p
            value += p*c.grade
            for i,flag in ((0,c.first),(2,c.any_tie)):
                if flag:
                    end[i] += min(0,p)
                    end[i+1] += max(0,p)
                else:
                    end[i] += p*c.grade
                    end[i+1] += p*c.grade
        tv = sum(map(abs,signed.values()))*HALF
        pv = sum(map(abs,by_page.values()))*HALF
        assert pv<=tv<=(HALF if shared else 1)
        assert end[2]<=end[0]<=value<=end[1]<=end[3]
        assert -tv<=end[2] and end[3]<=tv
        total.update(dict(difference=value,absolute=abs(value),higher=int(value>0),
                          lower=int(value<0),equal=int(value==0),changed=int(tv!=0),tv=tv,
                          page_change=int(pv!=0),page_tv=pv,first_min=end[0],first_max=end[1],
                          any_min=end[2],any_max=end[3]))
    return {k:F(t,len(x)) for k,t in total.items()}


def combine(rows,weights):
    assert len(rows)==len(weights)>0 and all(set(row)==set(rows[0]) for row in rows)
    den = sum(weights,F())
    assert den>0
    return {k:sum((x[k]*w for x,w in zip(rows,weights,strict=True)),F())/den for k in rows[0]}


def detail(case,laws,comparisons):
    dist = distributions(case,laws)
    records = {k:moments(v) for k,v in dist.items()}
    comparisons = [*comparisons,*[(x,k) for x in laws for k in case.controls]]
    shifts = {}
    for x,y in comparisons:
        t = differences(dist[x],dist[y],x in laws and y in laws)
        assert t['difference']==records[x]['score']-records[y]['score']
        shifts[x+'-'+y] = t
    return records,shifts


def single(case,basic=False):
    n = case.n
    grades = case.table
    diag = [grades[i][i] for i in range(n)]
    raw = theory.analyze(grades,diag)
    assert raw['C']==case.C
    laws = theory.laws(raw)
    score,shifts = detail(case,laws,PAIRS)
    assert all(v==score[k]['score'] for k,v in raw['levels'].items())
    info = raw['projection']
    v = dict(a=info['order']['energy'],b=info['pairs']['energy'],third=info['triangle'],
             fourth=info['four'],c=case.C,order_width=shifts['High-Low']['difference'],
             full_width=shifts['Max-Min']['difference'])
    v.update(order_sensitive=int(v['a']>0),pair_sensitive=int(v['b']>0),
             either=int(v['a']+v['b']>0),order_only=int(v['a']>0==v['b']),
             pair_only=int(v['b']>0==v['a']))
    assert 0<=v['order_width']<=v['full_width']
    if case.Z is not None:
        v.update(z=case.Z,own_advantage=case.C-case.Z)
        for k,t in raw['second'].items():
            v['J.'+k] = 2*t-case.C-case.Z
            assert v['J.'+k]==4*score[k]['score']-3*case.C-case.Z
    for k,t in raw['second'].items():
        v['second.'+k] = t
        for rival in case.controls:
            v['second.'+k+'-'+rival] = t-score[rival]['score']
    for k,t in score.items():
        v['score.'+k] = t['score']
        v['generated.'+k] = t['generated']
    if basic:
        s = F(n%2,n)
        u = v['score.Uniform']
        v.update(old_uniform=(1-s)*u+s*v['score.Short'],
                 old_widen=(1-s)*v['score.Widen']+s*v['score.B576'])
        if n%2==0:assert v['old_uniform']==u and v['old_widen']==v['score.Widen']
    return v,shifts,raw


def symmetric_bounds(e):
    """Y-X with signed uncertainty, opposite of the recorded X-Y."""
    swap = dict(first_min='first_max',first_max='first_min',any_min='any_max',any_max='any_min')
    return {k:-e[swap.get(k,k)] for k in ('difference',*swap)}


def crossings(levels,shifts,controls):
    branches = {}
    for name,high,low in (('order','High','Low'),('any','Max','Min')):
        results = {}
        for c in controls:
            a = shifts[high+'-'+c]
            b = symmetric_bounds(shifts[low+'-'+c])
            margin = min(a['difference'],b['difference'])
            assert a['difference']==levels['score.'+high]-levels['score.'+c]
            assert b['difference']==levels['score.'+c]-levels['score.'+low]
            results[c] = dict(strict=margin>0,margin=margin,high_minus_control=a,control_minus_low=b,
                              first=min(a['first_min'],b['first_min']),any_tie=min(a['any_min'],b['any_min']))
        branches[name] = results
    return branches


def aggregate(rows):
    cases = [t[0] for t in rows]
    controls = cases[0].controls
    assert all(g.controls==controls for g in cases)
    weights = [c.mass for c in cases]
    results = [r[1] for r in rows]
    lev = combine([z[0] for z in results],weights)
    shifts = {k:combine([z[1][k] for z in results],weights) for k in results[0][1]}
    hits = {k:sum(z[0][k] for z in results)
            for k in ('order_sensitive','pair_sensitive','either','order_only','pair_only')}
    grouped = {}
    for case,z in rows:
        group = grouped.setdefault(case.group,Counter())
        for k in hits:group[k] += z[0][k]
    active = {k:sum(x[k]>0 for x in grouped.values()) for k in hits}
    moves = {}
    for high,low in PAIRS:
        key = high+'-'+low
        by_group = Counter()
        t = Counter()
        for case,z in rows:
            v = z[1][key]
            by_group[case.group] += case.mass*v['difference']
            for j in ('higher','lower','equal','changed','page_change'):
                n = v[j]*len(case.displays)*case.n
                assert n.denominator==1
                t[j] += int(n)
            t['cases_higher'] += int(v['difference']>0)
            t['cases_lower'] += int(v['difference']<0)
        t['groups_higher'] = sum(v>0 for v in by_group.values())
        t['groups_lower'] = sum(v<0 for v in by_group.values())
        assert t['higher']+t['lower']+t['equal']==sum(c.n*len(c.displays) for c in cases)
        moves[key] = dict(t)
    cost = {}
    for k in ('Shared',*controls):
        charges = [combine([v.prices[k] for v in c.displays],[F(1)]*len(c.displays)) for c in cases]
        cost[k] = combine(charges,weights)
    ratio = None if lev['a']+lev['b']==0 else lev['a']/(lev['a']+lev['b'])
    meta = dict(cases=len(cases),inputs=sum(c.n*len(c.displays) for c in cases),
                groups=len({c.group for c in cases}),mass=sum(weights),counts=hits,active_groups=active,movements=moves)
    return dict(meta=meta,levels=lev,shifts=shifts,share=ratio,rms3=sqrt(lev['third']),rms4=sqrt(lev['fourth']),
                accounting=cost,crossings=crossings(lev,shifts,controls))


def floating(a):
    if isinstance(a,F):return float(a)
    if type(a) is dict:return {k:floating(v) for k,v in a.items()}
    if type(a) in (tuple,list):return [floating(v) for v in a]
    return a


def run(cases, basic=False):
    out = []
    receipts = []
    for case in cases:
        result = single(case,basic)
        out.append((case,result))
        receipts.append(dict(views=case.ids,group=case.group,mass=case.mass,**result[2]))
    ordered = {k:aggregate(t) if t else None for k,t in [
        ('all',out),('four',[z for z in out if z[0].n>=4])]}
    if ordered['four']:
        ordered['four']['relative_mass'] = ordered['four']['meta']['mass']/ordered['all']['meta']['mass']
    return floating(ordered),receipts
