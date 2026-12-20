"""Post hoc contrasts on all errors of the equal split, at fixed calibration.

Each grade belongs to one observed call. The equal split is also an option
inside Any. Give that one call a single grade before forming either event.
"""
from collections import Counter
from fractions import Fraction
from itertools import product
import json

from . import mass11 as base

ARMS=("000","001","keep","101","111","maximum")
MASKS=("all","gain","both_wrong","errors","correct")
RIVALS=("keep","maximum")


def readings(y,col):
    assert len(y)==13 and 0<=col<11 and all(t in (0,1) for t in y)
    return dict(zip(ARMS,(y[base.B],y[base.Q],y[col],y[base.R],y[base.O],max(y[:11])),strict=True))


def masks(arms):
    b,o=arms["000"],arms["111"]
    return dict(all=1,gain=(1-b)*o,both_wrong=(1-b)*(1-o),errors=1-b,correct=b)


def net(y,col):
    a=readings(y,col)
    v={(m,k):include*(a[k]-a["101"]) for m,include in masks(a).items() for k in RIVALS}
    for k in RIVALS:
        assert v["errors",k]==v["gain",k]+v["both_wrong",k]
        assert v["all",k]==v["errors",k]+v["correct",k]
    assert v["errors","maximum"]==a["maximum"]-max(a["000"],a["101"])
    return v


def possibilities(y,flags,col):
    assert len(y)==len(flags)==13 and all(t in (0,1) for t in flags)
    return [net(c,col) for c in product(*((0,1) if f else (v,) for v,f in zip(y,flags,strict=True)))]


def panel(rows,col):
    n=Counter()
    hits={key:Counter() for key in ARMS}
    win=Counter()
    lose=Counter()
    lo=Counter()
    hi=Counter()
    for r in rows:
        obs=readings(r.y,col)
        active=masks(obs)
        assert r.gain==active["gain"]
        for m,yes in active.items():
            n[m]+=yes
            for k,a in obs.items():
                hits[k][m]+=yes*a
        values=possibilities(r.y,r.flags,col)
        for key,d in net(r.y,col).items():
            win[key]+=d==1
            lose[key]+=d==-1
            lo[key]+=min(t[key] for t in values)
            hi[key]+=max(t[key] for t in values)
    compare={}
    for k in RIVALS:
        tests={}
        for m in MASKS:
            key=m,k
            d=hits[k][m]-hits["101"][m]
            assert d==win[key]-lose[key] and lo[key]<=d<=hi[key]
            tests[m]=dict(win=win[key],lose=lose[key],net=d,low=lo[key],high=hi[key])
        g=tests["gain"]["net"]
        f=tests["both_wrong"]["net"]
        if g<0 and f>0:
            cost=Fraction(f,-g)
            assert f+cost*g==0
            tests["break_even"]=str(cost)
        else:
            tests["break_even"]=None
        compare[k]=tests
    for a,h in hits.items():
        assert h["gain"]+h["both_wrong"]==h["errors"]
        assert h["all"]-n["correct"]==h["errors"]-(n["correct"]-h["correct"])
        h["lost"]=n["correct"]-h["correct"]
    assert hits["maximum"]["lost"]==0
    return dict(n=dict(n),hits={k:dict(v) for k,v in hits.items()},contrasts=compare)


def stability(rows,col):
    """Exact strict signs for whole-pair draws, not population tail areas."""
    items=[]
    tags=base.TAGS[1:]
    for row in rows:
        assert row.tag in tags
        options=possibilities(row.y,row.flags,col)
        items.append((row.tag,row.pair,net(row.y,col),options))
    output={}
    for arm in RIVALS:
        target={}
        for scenario in ("observed","universal"):
            info={}
            for m,orientation in (("gain",-1),("both_wrong",1),("errors",1)):
                key=m,arm
                group={tag:Counter() for tag in tags}
                for tag,idx,obs,values in items:
                    current=orientation*obs[key]
                    worst=min(orientation*x[key] for x in values)
                    assert current>=worst
                    group[tag][idx]+=current if scenario=="observed" else worst
                histograms=[Counter(t.values()) for t in group.values()]
                sizes=[sum(t.values()) for t in histograms]
                assert sizes==[157,226,174]
                law=base.law(histograms)
                total=sum(law.values())
                assert total==157**157 * 226**226 * 174**174
                actual=sum(sum(t.values()) for t in group.values())
                assert sum(x*n for x,n in law.items())==total*actual
                good=sum(n for x,n in law.items() if x>0)
                info[m]=dict(oriented=actual,strict=good,tie=law.get(0,0),
                             histograms=[sorted([x,c] for x,c in h.items()) for h in histograms])
            both=[info[m]["strict"] for m in ("gain","both_wrong")]
            info["joint"]=[max(0,sum(both)-total),min(both)]
            target[scenario]=info
        for m in ("gain","both_wrong","errors"):
            assert target["observed"][m]["strict"]>=target["universal"][m]["strict"]
        output[arm]=target
    return dict(total=total,comparisons=output)


def analyze(root=base.ROOT):
    parts={t:[] for t in base.TAGS}
    for r in base.rows(root):parts[r.tag].append(r)
    settings,_=base.choose(parts["familiar"])
    assert settings[0]==settings[1]==288
    col=base.MASS.index(settings[0])
    parts["evaluation"]=[r for k in base.TAGS[1:] for r in parts[k]]
    parts["pool"]=parts["familiar"]+parts["evaluation"]
    out={k:panel(rows,col) for k,rows in parts.items()}
    for name,tags in (("pool",base.TAGS),("evaluation",base.TAGS[1:])):
        for k in RIVALS:
            for m in MASKS:
                c=out[name]["contrasts"][k][m]
                for f in c:
                    assert c[f]==sum(out[t]["contrasts"][k][m][f] for t in tags)
    freq=stability(parts["evaluation"],col)
    for name,s in freq["comparisons"].items():
        for key in ("gain","both_wrong","errors"):
            d=out["evaluation"]["contrasts"][name][key]
            sign=-1 if key=="gain" else 1
            assert s["observed"][key]["oriented"]==sign*d["net"]
            assert s["universal"][key]["oriented"]==min(sign*d[t] for t in ("low","high"))
    return dict(selected=settings[0],panels=out,resampling=freq)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(analyze(),sort_keys=True,indent=2))
