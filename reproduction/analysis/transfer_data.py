"""Build supplier-side payoffs from held-fixed displays. Weights are fractions."""
from collections import Counter
from fractions import Fraction as F
from . import arrival_inputs as arrivals

DATA=arrivals.DATA/'transfer'
METRICS=('default.score','default.exact','literal.score','literal.exact')
MENUS=('ratio','one')
PANELS=('double','triple','long','external','external_fractional','window')
INPUTS=('double','triple','window')
CELLS=tuple((m,t) for m in arrivals.READERS for t in MENUS)
FLOOR=F(4,5)


def mean(x):
    a=list(x)
    assert a
    return sum(a,F(0))/len(a)


def weights(views,equal=False):
    """Keep singleton galleries in the component denominator until the final conditioning."""
    sizes=Counter()
    for v in views:
        n=len(v['labels'])
        assert n>=1 and v['pages']>=1
        sizes[v['group']]+=n
    items=[]
    for v in views:
        n=len(v['labels'])
        if n<2:continue
        items.append((F(1,n if equal else sizes[v['group']]),v))
    norm=sum(w*len(v['labels']) for w,v in items)
    assert norm>0
    return [(w/norm,v) for w,v in items]


def targets(v,null=False):
    m=v['pages']
    assert all(z and all(type(j) is int and 0<=j<m for j in z) for z in v['labels'])
    return [tuple(F(z.count(slot),len(z)) for slot in range(m+int(null))) for z in v['labels']]


def agreement(table):
    n=len(table)
    assert n>1 and all(sum(t)==1 for t in table)
    sums=list(map(sum,zip(*table,strict=True)))
    return sum(g*(sums[t]-g) for row in table for t,g in enumerate(row))/(n*(n-1))


def level(q,m,menu,j,metric):
    label,literal=metric.split('.')
    records=q['readers'][m]['calls'][menu+str(j)]
    assert len(records)==len(q['targets'])
    vals=[r[int(label=='literal')] for r in records]
    return mean(F(x) if literal=='score' else F(int(x==1)) for x in vals)


def loaded(panel,root=arrivals.DATA):
    assert panel in INPUTS
    views=arrivals.read(panel,root)[0]
    p=3 if panel=='triple' else 2
    return [dict(group=g['group'],labels=[t['targets'] for t in g['questions']],pages=p,
                 chosen=[t['large'] for t in g['questions']],requests=g['questions']) for g in views]


def answer(v,cell,metric):
    return [tuple(level(q,*cell,j,metric) for j in range(v['pages'])) for q in v['requests']]


def columns(table,weight,paired):
    """Return weighted payoffs (own, other, uniform contribution, source partner gap)."""
    n=len(table)
    assert n>1 and (n==4 or not paired)
    m=len(table[0])
    total=list(map(sum,zip(*table,strict=True)))
    for i,row in enumerate(table):
        z=mean(row)
        terms=[]
        for j,g in enumerate(row):
            assert 0<=g<=1
            other=(total[j]-g)/(n-1)
            change=F(0)
            if paired:
                same=table[i^1][j]
                cross=(table[i^2][j]+table[i^3][j])/2
                change=(same-cross)/2
            terms.append((weight*g,weight*other,weight*z,weight*change))
        assert len(terms)==m
        yield terms


def table(views,*,cell=None,metric=None,equal=False,null=False,paired=False):
    assert (cell is None)==(metric is None)
    assert cell is None or cell in CELLS and metric in METRICS and not null
    entries=[];chosen=[]
    p=F(0)
    for w,v in weights(views,equal):
        q=targets(v,null)
        p+=w*len(q)*agreement(q)
        scores=q if cell is None else answer(v,cell,metric)
        entries.extend(columns(scores,w,paired))
        if 'chosen' in v:
            assert len(v['chosen'])==len(scores)
            chosen.extend(v['chosen'])
    assert not chosen or len(chosen)==len(entries)
    return entries,tuple(chosen),p


def evaluate(entries,chosen,extra=()):
    assert len(entries)==len(chosen)
    assert not extra or (0<=extra[0]<len(entries) and 0<extra[2]<1)
    result=[F(0)]*4
    for i,(row,k) in enumerate(zip(entries,chosen,strict=True)):
        assert 0<=k<len(row)
        x=row[k]
        if extra and i==extra[0]:
            _,j,u=extra
            assert 0<=j<len(row) and j!=k
            x=tuple((1-u)*a+u*b for a,b in zip(x,row[j],strict=True))
        for j,v in enumerate(x):result[j]+=v
    return tuple(result)


def transform(items,key):
    c,o,z,b=items
    if key=='J':return 2*o-c-z
    if key=='J0':return 2*o-c
    if key=='H-M':return b
    raise KeyError(key)


def synthetic(case):
    """Two annotation tables matching all headline properties but with different lower bounds."""
    assert case in ('A','B')
    lengths=[11]*10+[6]*5 if case=='A' else [10]*15
    return [dict(group=i,pages=2,labels=[[0]]*a+[[1]]*(11-a)) for i,a in enumerate(lengths)]
