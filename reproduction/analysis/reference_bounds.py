"""Finite sign protection under missing reference answers. One key serves both page orders."""
from itertools import accumulate
from .reference_inputs import SCALE,INDEX,MODELS

TERMS=('H-M','H-b576','H-short','H-widen','M-b576','M-short','M-widen','C-Z','S-Z','X-Z')
CELLS=tuple(m+'.'+b for m in MODELS for b in ('ratio','one'))
RIVALS=('b576','short','widen')
NAMES=tuple(cell+'.'+k for cell in CELLS for k in TERMS)
REQUESTS=(0,1,5,24,48,96,238,476)
UNITS=(0,1,6,12,24,59,118)
THREATS=('extend','one','replace','remove')
DIV=8*SCALE


def weights(displays,i,labels,n,only=None):
    # Each display contributes four eighths to a source question.
    result={}
    for cell in CELLS:
        model,menu=cell.split('.')
        w={k:[0]*n for k in ('H','M','b576','short','widen','C','S','X','Z')}
        assert only in (None,0,1)
        # Repeating one display uses unit mass on it, keeping the integer scale.
        for j in ((0,1) if only is None else (only,only)):
            v=displays[j]
            q=v['questions']
            def code(arm):return labels[INDEX[j,model,arm]]
            def at(t):return code(menu+str(q[t]['large']))
            w['H'][at(i)]+=2
            w['H'][at(i^1)]+=2
            w['M'][at(i)]+=2
            w['C'][at(i)]+=4
            w['S'][at(i^1)]+=4
            for p in (i^2,i^3):
                w['M'][at(p)]+=1
                w['X'][at(p)]+=2
            for slot in (0,1):w['Z'][code(menu+str(slot))]+=2
            w['short'][code(menu+str(q[i]['small']))]+=4
            w['b576'][code('b576')]+=4
            w['widen'][code('b384')]+=2
            w['widen'][code('b768')]+=2
        assert all(sum(row)==8 for row in w.values())
        for term in TERMS:
            a,b=term.split('-')
            col={z:l-r for z,(l,r) in enumerate(zip(w[a],w[b],strict=True)) if l!=r}
            assert sum(col.values())==0 and sum(map(abs,col.values()))<=16
            result[cell+'.'+term]=col
    assert tuple(result)==NAMES
    return result


def range_for(w,g,h,sim,exact):
    """All quantities are integers at a common dyadic scale. Return losses and gains."""
    assert len(g)==len(h)==len(sim)>0 and sum(w.values())==0
    assert all(0<=x<=y<=SCALE for x,y in zip(g,h,strict=True))
    here=sum(c*g[k] for k,c in w.items())
    down=sum(-c*(h[k]-g[k]) for k,c in w.items() if c<0)
    up=sum(c*(h[k]-g[k]) for k,c in w.items() if c>0)
    losses=down+sum(c*g[k] for k,c in w.items() if c>0)
    gains=up-sum(c*g[k] for k,c in w.items() if c<0)
    if exact:
        assert all(v in (0,SCALE) for v in g)
        possibilities=[c*(h[k]-g[k]) for k,c in w.items()]
    else:
        # A blank candidate has zero similarity to every nonblank output. It adds only a no-op.
        possibilities=[sum(c*max(0,min(h[k],col[k])-g[k]) for k,c in w.items()) for col in sim]
    one_down=-min([0,*possibilities])
    one_up=max([0,*possibilities])
    assert 0<=one_down<=down<=losses and 0<=one_up<=up<=gains
    assert -DIV<=here-losses<=0<=here+gains<=DIV
    return here,(down,up),(one_down,one_up),(losses,gains)


def critical(total,lows,highs):
    assert lows[0]==highs[0]==total and len(lows)==len(highs)
    if total==0:return 0
    bad=(lambda v:v<=0) if total>0 else (lambda v:v>=0)
    return next((j for j,v in enumerate(lows if total>0 else highs) if bad(v)),None)


def reduce(records,requests=REQUESTS,units=UNITS):
    assert records and len(records)%4==0
    n=len(records)
    actual=[v[0] for v in records]
    total=sum(actual)
    def show(x,d=n):
        assert type(x) is int and d>0
        return x/(d*DIV)
    fraction=show(total)
    res=dict(est=fraction,sign=(1 if total>0 else -1 if total<0 else 0),threats={})
    for index,rule in enumerate(THREATS[:3],1):
        choices=[v[index] for v in records]
        losses,benefits=zip(*choices,strict=True)
        assert min(losses)>=0 and min(benefits)>=0
        lows=[total-v for v in accumulate(sorted(losses,reverse=True),initial=0)]
        highs=[total+v for v in accumulate(sorted(benefits,reverse=True),initial=0)]
        count=critical(total,lows,highs)
        res['threats'][rule]=dict(first=count,at={str(k):[show(lows[k]),show(highs[k])] for k in requests})
    for k in requests:
        a,b,c=(res['threats'][q]['at'][str(k)] for q in THREATS[:3])
        assert c[0]<=a[0]<=b[0]<=fraction<=b[1]<=a[1]<=c[1]
    first=[res['threats'][q]['first'] for q in ('replace','extend','one')]
    assert first[0] is not None
    a,b,c=[n+1 if v is None else v for v in first]
    assert 0<=a<=b<=c<=n+1
    scores=[sum(actual[i:i+4]) for i in range(0,n,4)]
    size=n//4
    lows=[total-z for z in accumulate(sorted(scores,reverse=True),initial=0)][:-1]
    highs=[total-z for z in accumulate(sorted(scores),initial=0)][:-1]
    assert len(lows)==len(highs)==size and all(v<=w for v,w in zip(lows,highs,strict=True))
    res['threats']['remove']=dict(first=critical(total,lows,highs),
        at={str(k):[show(lows[k],n-4*k),show(highs[k],n-4*k)] for k in units})
    return res,[show(x,4) for x in scores]


def weakest(cols):
    outcome={}
    for rule in THREATS:
        counts=[c['threats'][rule]['first'] for c in cols]
        outcome[rule]=min((x for x in counts if x is not None),default=None)
    return outcome

