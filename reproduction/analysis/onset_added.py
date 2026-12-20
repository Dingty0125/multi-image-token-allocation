"""When loss of a pattern means more correct grades, including the baseline."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import argparse
import json

from . import onset as o
from . import onset_changes as change
from . import onset_results as results

# Three nested sets among losses. An added baseline success can break eligibility.
KINDS=("J","A","U")
NO_LOSS=0


def event(first,second):
    """Class 0 means no loss, 1 other loss, 2 extra baseline, 3 extra controls, 4 extra C alone."""
    if first!=o.F or second==first:
        return NO_LOSS
    if any(b<a for a,b in zip(first,second,strict=True)):
        return 1
    if second[0]=="1" or second[4]=="1":
        return 2
    return 4 if second=="00110111" else 3


@lru_cache(None)
def possible(first,second,native):
    shared=(0,3,4,7) if native else (4,7)
    assert all(first[j]==second[j] for j in shared)
    # Losing a switch requires a particular first reading, fixing all shared bits.
    if any(a not in ("?",b) for a,b in zip(first,o.F,strict=True)):
        return frozenset([NO_LOSS])
    choices=["01" if b=="?" and j not in shared else o.F[j] if j in shared else b
             for j,b in enumerate(second)]
    values={event(o.F,"".join(x)) for x in product(*choices)}
    if "?" in first:
        values.add(NO_LOSS)
    return frozenset(values)


def limits(cases,k):
    """Compute attained count/denominator pairs before reducing fractions."""
    choices=[{0 if x==0 else 1 if x>=k else -1 for x in row} for row in cases]
    assert all(choices)
    def witness(fn):
        pick=[fn(r) for r in choices]
        plus,minus=pick.count(1),pick.count(-1)
        return [plus,plus+minus]
    a,b=witness(min),witness(max)
    lost=[sum(0 not in v for v in choices),sum(v!={0} for v in choices)]
    return dict(lost=lost,margin=[2*z-l for z,l in (a,b)],
                share=[a,b] if lost[0]>0 else None)


def summarize(rows,grade,native,first="QR",second="PR"):
    observed=[]
    clear=[]
    options=[]
    for r in rows:
        a,b=r[first],r[second]
        status=event(a[grade],b[grade])
        s,t=change.release(a,grade),change.release(b,grade)
        assert all(s[j]==t[j] and a[grade][j]==b[grade][j] for j in ((0,3,4,7) if native else (4,7)))
        possible_states=possible(s,t,native)
        assert status in possible_states
        observed.append(status)
        if "?" not in s+t:
            clear.append(status)
        options.append(possible_states)
    out={}
    for name,k in zip(KINDS,(4,3,2),strict=True):
        bounds=limits(options,k)
        def count(events):
            return [sum(x>=k for x in events),sum(x>0 for x in events)]
        yes,total=count(observed)
        assert bounds["lost"][0]<=total<=bounds["lost"][1]
        assert bounds["margin"][0]<=2*yes-total<=bounds["margin"][1]
        if bounds["share"]:
            (a,n),(b,m)=bounds["share"]
            assert a*total<=n*yes and yes*m<=b*total
        out[name]=dict(observed=[yes,total],clear=count(clear),**bounds)
    assert out["U"]["observed"][0]-out["A"]["observed"][0]==observed.count(2)
    if native:
        assert out["A"]==out["U"]
    return out


def analyze(root=o.DATA):
    history=o.before(o.load(root/"rktrain3.json.gz"))
    grid=results.validated(o.load(root/"oitrain3.json.gz"),history)
    previous=change.analyze(root)
    out={}
    for path,num in (("fixed",55),("native",37)):
        rows=results.observations(grid,history,path)
        original=[r for r in rows if r["history"]["score"]==o.F]
        assert len(original)==num
        native=path=="native"
        out[path]={}
        for g in o.GRADES:
            entry=dict(original=summarize(original,g,native),all=summarize(rows,g,native),
                       reverse=summarize(rows,g,native,"PR","QR"))
            for name in ("original","all"):
                base=previous[path][g][name]
                for short,metric in (("A","more_added"),("J","more_C384")):
                    obs=entry[name][short]
                    assert obs["margin"]==base["bounds"][metric] and obs["lost"]==base["bounds"]["lost"]
                    for sub in ("observed","clear"):
                        x,l=obs[sub]
                        assert 2*x-l==base[sub][metric] and l==base[sub]["lost"]
            out[path][g]=entry
    return out


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grades",type=Path,default=o.DATA)
    print(json.dumps(analyze(p.parse_args().grades),sort_keys=True,allow_nan=False))
