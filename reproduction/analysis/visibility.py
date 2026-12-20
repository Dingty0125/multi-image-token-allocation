"""Sensitivity to cue visibility. Each cue keeps or loses four linked requests.

Run from the reproduction directory with python -B -m analysis.visibility.
Only the recorded judgments, official designations and anonymous grades enter.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json
from math import sqrt
import numpy as np

from .eight_choices import inputs, sample, SIZES, TAGS, ROOT

STATES=("YN","NY","YY","NN","U")
MASKS=("all","both","removed","first","second")
ORDER=("with","without")
TERMS=("PP","QQ","MC","MCk","MR","MRk","RO")
SEED=261495
DRAWS=100_000
ORDER_STAT=95_001


def aligned(key):
    assert len(key)==2 and all(c in ("Y","N","U") for c in key)
    return "U" if "U" in key else key


def signed(y):
    """On gains, start M,C together at P or Q. M=001, C=100, R=101 otherwise."""
    g=(1-y[0])*y[7]
    return (g*(y[3]-y[4]),g*(y[1]-y[6]),
            y[1]-y[4],g*(y[1]-y[4]),y[1]-y[5],g*(y[1]-y[5]),y[5]-y[7])


@lru_cache(None)
def extremes(y,flags):
    """Each physical call takes one value in a request, also for eligibility."""
    trials=[signed(a) for a in product(*[(0,1) if u else (v,) for v,u in zip(y,flags,strict=True)])]
    return tuple((min(q),max(q)) for q in zip(*trials,strict=True))


def grade_cell(miss,y,f):
    g=(1-y[0])*y[7]
    total=Counter(n=1,miss=miss,gain=g,wrong_gain=miss*g,marked=int(any(f)),
                  pp_all=y[3]-y[4],qq_all=y[1]-y[6],
                  first_p=y[3]*g,second_p=y[4]*g,first_q=y[1]*g,second_q=y[6]*g)
    total.update({format(j,"03b"):x for j,x in enumerate(y)})
    total.update({"K"+format(j,"03b"):x*g for j,x in enumerate(y)})
    lohi=extremes(y,f)
    for t,v,(a,b) in zip(TERMS,signed(y),lohi,strict=True):
        assert a<=v<=b
        total[t]=v
        total[t+"_lo"]=a
        total[t+"_hi"]=b
    return total


def add(rows):
    out=Counter()
    for x in rows:out.update(x)
    return out


def cues(tag,rows,records):
    n,m=SIZES[tag]
    offset=136 if tag=="single" else 0
    assert len(records)==n and all(len(g)==m//4 for g in records)
    cells=defaultdict(dict)
    for idx,(g,miss,y,flags) in enumerate(sample(rows,tag,offset)):
        r=rows[idx]
        turn=r["display"]
        j,absent=divmod(r["iteration"],2)
        side,_=records[g][j]
        assert type(side) is int and side in (0,1)
        assert r["annotated"]==side^turn^absent
        assert (turn,absent) not in cells[g,j]
        cells[g,j][turn,absent]=grade_cell(miss,y,flags)
    assert len(cells)==n*(m//4)
    for (g,j),values in sorted(cells.items()):
        owner,labels=records[g][j]
        assert len(labels)==2
        a,b=map(aligned,labels)
        yes=a=="YN" and b=="YN"
        masks=("all","both" if yes else "removed")
        masks+=("first",)*(a=="YN")+("second",)*(b=="YN")
        assert len(values)==4
        pieces=[add(values[d,x] for d in (0,1)) for x in (0,1)]
        yield dict(group=g,term=j,owner=owner,codes=labels,cell=(a,b),masks=masks,
                   with_=pieces[0],without=pieces[1],both=add(pieces))


def delete_count(x):
    """Minimum whole-cue removals to make the oriented sum nonpositive."""
    goal=sum(x)
    if goal<=0:return 0
    for i,v in enumerate(sorted(x,reverse=True),1):
        goal-=v
        if goal<=0:return i
    raise ArithmeticError("all removed")


def sensitivity(rows,name):
    groups={k:[v["both"] for v in rows if k in v["masks"]] for k in MASKS[:3]}
    removed=groups["removed"]
    kept=add(groups["both"])
    out={}
    for role in ("all","both"):
        current=groups[role]
        net=sum(d[name] for d in current)
        start=(net>0)-(net<0)
        key=name+("_lo" if start>0 else "_hi")
        out[role]=dict(net=net,
            recorded=delete_count([start*d[name] for d in current]),
            adverse=delete_count([start*d[key] for d in current]))
    for case,lo,hi in (("readmit","",""),("free","_lo","_hi")):
        out[case]=[
            kept[name+lo]+sum(min(0,d[name+lo]) for d in removed),
            kept[name+hi]+sum(max(0,d[name+hi]) for d in removed)]
    assert out["free"][0]<=out["readmit"][0]<=out["all"]["net"]<=out["readmit"][1]<=out["free"][1]
    return out


def breakdown(rows):
    def count(r):
        ans={}
        for output,key in zip(("with","without","both"),("with_","without","both"),strict=True):
            ans[output]=dict(add(v[key] for v in r))
        ans.update(cues=len(r),pairs=len({(x["panel"],x["group"]) for x in r}))
        return ans
    partitions={k:count([c for c in rows if k in c["masks"]]) for k in MASKS}
    for h in ("with","without","both"):
        joined=add(partitions[k][h] for k in ("both","removed"))
        assert joined==Counter(partitions["all"][h])
    all_states={x+y:count([c for c in rows if c["cell"]==(x,y)]) for x,y in product(STATES,repeat=2)}
    conf=Counter()
    for c in rows:
        for x,y in zip(*c["codes"],strict=True):conf[x+y]+=1
    assert sum(conf.values())==2*len(rows)
    assert all_states["YNYN"]==partitions["both"]
    for h in ("with","without","both"):
        assert add(d[h] for d in all_states.values())==Counter(partitions["all"][h])
    return dict(samples=partitions,cells=all_states,response_pairs={a+b:conf[a+b] for a,b in product("YNU",repeat=2)},
                sensitivity={t:sensitivity(rows,t) for t in TERMS})


def boot_panel(rows,n,rng):
    """Keep the original pair denominator, also when a pair contributes nothing."""
    names=TERMS+("PP_hi","QQ_lo")
    counts=np.zeros((n,len(names)),dtype=np.int64)
    for c in rows:
        if "both" in c["masks"]:
            counts[c["group"]]+=[c["both"][t] for t in names]
    draws=np.empty((DRAWS,len(names)),dtype=np.int64)
    # Equivalent to one C-order (100000,n) draw, without the large indexing temporary.
    for s in range(0,DRAWS,1000):
        ids=rng.integers(0,n,size=(1000,n),dtype=np.int64)
        draws[s:s+1000]=counts[ids].sum(axis=1,dtype=np.int64)
    return counts.sum(axis=0),draws


def event(draws):
    nominal=(draws[:,0]<0)&(draws[:,1]>0)
    adverse=(draws[:,-2]<0)&(draws[:,-1]>0)
    assert not (adverse & ~nominal).any()
    return np.column_stack((nominal,adverse))


def simultaneous(terms,order):
    """Use exact ranks and squared distances for the max-standardized test."""
    n=len(terms[0][2])
    assert n>1 and 1<=order<=n
    active=[]
    possible=set()
    reports={}
    for name,x,draw,lo,hi in terms:
        assert len(draw)==n and lo<=x<=hi and name not in reports
        d=(draw-x).astype(np.int64)
        assert int(abs(d).max())<=8440 and n<=100_000
        v=Fraction(n*int(d@d)-int(d.sum())**2,n*(n-1))
        assert v>=0
        reports[name]=dict(value=x,flags=[lo,hi],variance=str(v),
                           interval=None,rad_sq=None,direction=None)
        if v:
            magnitudes,inverse=np.unique(abs(d),return_inverse=True)
            table=[Fraction(int(k)**2)/v for k in magnitudes]
            possible.update(table)
            active.append((name,v,table,inverse.ravel()))
    if not active:
        return dict(active=0,critical=None,critical_sq=None,terms=reports)
    ratios=sorted(possible)
    rank={z:i for i,z in enumerate(ratios)}
    best=np.zeros(n,dtype=np.int64)
    for _,_,table,ids in active:
        best=np.maximum(best,np.array([rank[v] for v in table],dtype=np.int64)[ids])
    cutoff=int(np.partition(best,order-1)[order-1])
    target=ratios[cutoff]
    for name,v,_,_ in active:
        r=reports[name]
        x=r["value"]
        lo,hi=r["flags"]
        radius=target*v
        width=sqrt(radius)
        r["interval"]=[x-width,x+width]
        r["rad_sq"]=str(radius)
        sign=int(lo>0)-int(hi<0)
        r["direction"]=sign if x*x>radius else 0
    return dict(active=len(active),critical=sqrt(target),critical_sq=str(target),
                less=int((best<cutoff).sum()),at_most=int((best<=cutoff).sum()),terms=reports)


def audit(observations,root=ROOT):
    assert __debug__
    assert observations["unit"]=="cue" and observations["order"]=="designated positive then partner"
    assert set(observations["panels"])==set(TAGS)
    entries=inputs(root)
    data={}
    rng=np.random.Generator(np.random.PCG64(SEED))
    draws={}
    point={}
    pooled=[]
    events={}
    for tag in TAGS:
        group=list(cues(tag,entries[tag],observations["panels"][tag]))
        for c in group:c["panel"]=tag
        pooled.extend(group)
        data[tag]=breakdown(group)
        point[tag],draws[tag]=boot_panel(group,SIZES[tag][0],rng)
        events[tag]=event(draws[tag])
    data["pool"]=breakdown(pooled)
    point["pool"]=sum(point.values())
    draws["pool"]=sum(draws.values())
    events["pool"]=event(draws["pool"])
    events["joint"]=events["familiar"] & events["single"]
    terms=[]
    for tag in (*TAGS,"pool"):
        s=data[tag]["samples"]["both"]["both"]
        for j,t in enumerate(TERMS if tag=="pool" else TERMS[:2]):
            assert int(point[tag][j])==s.get(t,0)
            terms.append((tag+"_"+t,s.get(t,0),draws[tag][:,j],s.get(t+"_lo",0),s.get(t+"_hi",0)))
    assert len(terms)==15
    tests=simultaneous(terms,ORDER_STAT)
    tests.update(seed=SEED,draws=DRAWS,order=ORDER_STAT,joint_counts={k:a.sum(axis=0).tolist() for k,a in events.items()})
    tests["reversals"]={t:(tests["terms"][t+"_PP"]["direction"]==-1 and tests["terms"][t+"_QQ"]["direction"]==1)
                        for t in (*TAGS,"pool")}
    tests["primary"]=tests["reversals"]["familiar"] and tests["reversals"]["single"]
    initial=data["pool"]["samples"]["all"]
    assert initial["cues"]==1055 and initial["pairs"]==693
    assert [initial["both"][t] for t in ("n","miss","gain","PP","QQ")]==[4220,166,522,-216,160]
    assert [initial[t]["QQ"] for t in ORDER]==[11,149]
    assert [initial["both"][t] for t in TERMS[2:]]==[222,-48,-122,-116,263]
    return dict(panels=data,tests=tests)


def main():
    observations=json.loads((ROOT/"visibility"/"observations.json").read_bytes())
    print(json.dumps(audit(observations),sort_keys=True,indent=2))


if __name__=="__main__":
    main()
