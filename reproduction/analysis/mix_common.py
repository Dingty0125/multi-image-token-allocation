"""One pair of matched workloads for all six primary cells. Verify with rational arithmetic."""
from fractions import Fraction as F
from collections import Counter
from itertools import product
from . import mix_laws as law
from .mix_laws import mean
from .mix_inputs import reference

TARGETS=('short','widen','b576','best')


def objectives(table,rival):
    n=len(next(iter(table.values()))['H'])
    z=[F()]*n
    rows=[]
    for name,data in table.items():
        b=mean(data['M'])
        d=[v/n for v in reference(data)]
        reverse=[-v for v in d]
        if rival=='gap':
            rows.append((name,F(),d+reverse))
        else:
            level=data['rivals'][rival]
            rows.append((name+'.over',b-level,d+z))
            rows.append((name+'.under',level-b,z+reverse))
    return rows


def values(rows,x,y):
    return {k:b+sum(a*t for a,t in zip(c,x+y,strict=True)) for k,b,c in rows}


def repair(vector,groups,p,integer=False):
    """Round a numerical proposal to a feasible rational point, then assess its actual value."""
    assert not integer or p is None
    if integer:
        assert all(abs(t-round(t))<1e-5 for t in vector)
        return [F(round(t)) for t in vector]
    ans=[min(F(1),max(F(),F(float(t)).limit_denominator(10**9))) for t in vector]
    for ids in groups:
        change=p*len(ids)-sum(ans[i] for i in ids)
        assert abs(change)<F(1,10000)
        for i in ids:
            dx=max(-ans[i],min(1-ans[i],change))
            ans[i]+=dx
            change-=dx
            if change==0:break
        assert change==0
    return ans


def dual_bound(rows,groups,prices,p):
    """Any convex combination of the constraints gives an upper bound after maximization."""
    assert sum(prices)==1 and min(prices)>=0 and len(prices)==len(rows)
    n=sum(map(len,groups))
    b=sum(a*r[1] for a,r in zip(prices,rows,strict=True))
    coeff=[sum(a*t for a,t in zip(prices,c,strict=True)) for c in zip(*(r[2] for r in rows),strict=True)]
    paths=[]
    for v in (coeff[:n],coeff[n:]):
        ids=law.orders(groups,v)['early']
        # law.curve returns a mean. Here the coefficients already include the denominator.
        paths.append(law.curve(ids,F(),[k*n for k in v]))
    if p is None:
        return b+max(sum(h[t] for h in paths) for t in law.knots(groups))
    return b+sum(law.evaluate(h,p) for h in paths)


def audit(rows,groups,x,y,p,prices=None,discrete=False):
    n=sum(map(len,groups))
    assert len(x)==len(y)==n and min(x+y)>=0 and max(x+y)<=1
    assert sorted(i for ids in groups for i in ids)==list(range(n))
    counts=[]
    for ids in groups:
        a,b=[sum(seq[i] for i in ids) for seq in (x,y)]
        assert a==b and (discrete or a==p*len(ids))
        counts.append(a)
    if discrete:assert p is None and prices is None and set(x+y)<={0,1}
    else:assert 0<=p<=1
    q=values(rows,x,y)
    low=min(q.values())
    result=dict(point={k:float(t) for k,t in q.items()},achieved=float(low),exact=str(low),
                counts=[str(t) for t in counts],share=float(mean(x)),share_exact=str(mean(x)),
                changing=sum(a!=b for a,b in zip(x,y,strict=True)),switch_rate=float(mean(abs(a-b) for a,b in zip(x,y,strict=True))))
    if prices is not None:
        demand=None if prices['free'] else p
        high=dual_bound(rows,groups,prices['mix'],demand)
        assert 0<=high-low<F(1,10**7),(float(low),float(high),float(high-low))
        result.update(upper=float(high),upper_exact=str(high),residual=float(high-low))
    return result


def propose(groups,rows,p=None,integer=False):
    """Numerical search provides candidates only. No numerical tolerance decides a sign."""
    import numpy as np
    from scipy.optimize import linprog,milp,LinearConstraint,Bounds
    n=sum(map(len,groups))
    assert not integer or p is None
    eq=[]
    rhs=[]
    for ids in groups:
        z=np.zeros(2*n+2)
        z[ids]=1
        if integer:
            z[[i+n for i in ids]]=-1
            eq.append(z)
            rhs.append(0.)
        else:
            z[-2]=-len(ids)
            eq.append(z)
            rhs.append(0.)
            w=np.r_[np.zeros(n),z[:n],z[-2:]]
            eq.append(w)
            rhs.append(0.)
    a,b=map(np.array,(eq,rhs))
    m=np.array([[-float(x)*n for x in t]+[0.,1.] for _,_,t in rows])
    v=np.array([float(k)*n for _,k,_ in rows])
    objective=np.r_[np.zeros(2*n+1),-1.]
    box=[(0.,1.)]*(2*n)+[(0.,1.) if p is None else (float(p),float(p)),(-n,n)]
    if integer:
        result=milp(objective,integrality=np.r_[np.ones(n*2),0,0],
            bounds=Bounds(*zip(*box,strict=True)),constraints=[LinearConstraint(a,b,b),LinearConstraint(m,-np.inf,v)],
            options=dict(mip_rel_gap=.002,node_limit=600))
        # SciPy can map a HiGHS solution limit to 4 even with a feasible incumbent.
        # Only the independently verified rounded witness is used for a discrete lower bound.
        limited=result.status==4 and 'Solution limit reached' in result.message
        assert result.x is not None and (result.status in (0,1) or limited),result.message
        prices=None
        value=None
    else:
        result=linprog(objective,A_ub=m,b_ub=v,A_eq=a,b_eq=b,bounds=box,method='highs',
                       options=dict(dual_feasibility_tolerance=1e-9,primal_feasibility_tolerance=1e-9))
        assert result.success,result.message
        value=p if p is not None else F(float(result.x[-2])).limit_denominator(10**9)
        w=[max(F(),-F(float(t)).limit_denominator(10**9)) for t in result.ineqlin.marginals]
        prices=dict(free=p is None,mix=[t/sum(w) for t in w])
    x,y=[repair(z,groups,value,integer) for z in (result.x[:n],result.x[n:2*n])]
    report=audit(rows,groups,x,y,value,prices,integer)
    if prices is not None:prices=dict(free=prices['free'],mix=list(map(str,prices['mix'])))
    return dict(x=list(map(str,x)),y=list(map(str,y)),p=None if value is None else str(value),
                prices=prices,discrete=integer,summary=report)


def verify(groups,rows,record,preset):
    x,y=[list(map(F,record[k])) for k in ('x','y')]
    integer=preset=='binary'
    assert integer==record['discrete']
    p=None if integer else F(record['p'])
    prices=record['prices']
    if integer:assert record['p'] is prices is None
    else:
        assert prices['free']==(preset=='free')
        if preset!='free':assert p==F(preset)
        prices=dict(free=prices['free'],mix=list(map(F,prices['mix'])))
    assert audit(rows,groups,x,y,p,prices,integer)==record['summary']
    return x,y


def schedules(table,groups,published=None):
    out={}
    for target in ('gap',*TARGETS):
        rows=objectives(table,target)
        specs=['1/2','binary'] if target=='gap' else ['free',*map(str,law.READOUT),'binary']
        out[target]={}
        for spec in specs:
            if published is None:
                p=None if spec in ('free','binary') else F(spec)
                result=propose(groups,rows,p,spec=='binary')
            else:result=published[target][spec]
            verify(groups,rows,result,spec)
            out[target][spec]=result
    assert published is None or out==published
    return out


def balance(specs,x,y):
    """Enumerate all 8 visits per gallery. Match vector, pairing and supplier orientation jointly."""
    assert set(x+y)<={0,1}
    pairs=(((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2)))
    def census(z):
        cross=Counter()
        for i,t in enumerate(z):
            firsts=Counter()
            for r,s,b in product(range(2),repeat=3):
                k=0 if t else b+1
                supplier=tuple(pair[d] for pair,d in zip(pairs[k],(r,s),strict=True))
                cross[specs[i],k,supplier]+=1
                firsts.update(supplier)
            assert firsts=={j:4 for j in range(4)}
        assert sum(cross.values())==8*len(specs)
        return cross
    a,b=map(census,(x,y))
    return dict(identical=a==b,visits=sum(a.values()),support=[len(a),len(b)],moved=sum((a-b).values()))


def transfer(specs,table,certificates):
    out={}
    for target,typ in [('gap','1/2'),('gap','binary'),('short','free'),('short','binary')]:
        cert=certificates[target][typ]
        x,y=[list(map(F,cert[k])) for k in ('x','y')]
        assert len(x)==len(y)==len(specs)
        changed=[sum(x[i]-y[i] for i in ids) for ids in law.strata(specs)]
        row=out[target+'.'+typ]=dict(profile_drift=sum(t!=0 for t in changed),
            profile_total_variation=float(sum(map(abs,changed))/len(x)),cells={})
        if typ=='binary':
            row['counts']=balance(specs,x,y)
            assert row['counts']['moved']==8*sum(map(abs,changed))
        for cell,data in table.items():
            d=reference(data)
            a,b=[mean(data['M'])+mean(t*s for t,s in zip(d,u,strict=True)) for u in (x,y)]
            q=law.box_total([s-t for s,t in zip(x,y,strict=True)],data['boxes'])
            assert q[0]==a-b
            row['cells'][cell]=dict(x=float(a),y=float(b),net=list(map(float,q)),exact=str(a-b),
                against={k:[float(a-lev),float(lev-b)] for k,lev in data['rivals'].items()})
    return out
