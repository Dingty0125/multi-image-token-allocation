"""A sufficient majority check from pairwise photo summaries, without linked grades.

The inputs to majority are discordant win counts, arm flag counts, and strata
(pairs, requests per pair, number of Hard wins over O). Each grade is binary.
All margins must describe the same complete readings and routing. See SITE_CREDIT.md.
"""
from collections import Counter
from fractions import Fraction as F
from math import factorial, prod
from pathlib import Path
import argparse
import json

from .photo_pool import law


def majority(strata, hard_over_z, flags, denominator=180):
    """Return conservative sufficient conditions, never an estimate of the overlap."""
    assert all(type(c) is int and c>=0 for c in (*flags, hard_over_z))
    assert strata and all(type(i) is int for row in strata for i in row)
    assert all(n>0 and w>0 and 0<=g<=n*w for n,w,g in strata)
    assert type(denominator) is int and denominator>=2
    fo,fz,fh=flags
    total=sum(n*w for n,w,g in strata)
    assert max(fo,fz,fh,hard_over_z)<=total
    g=sum(g for n,w,g in strata)
    r=max(0,g-hard_over_z)
    u=2*r-g
    # For c=(2z-1)(1-o)h, a single change costs at most 1,2,1.
    cost=fo+2*fz+fh
    v=sum(w*a for n,w,a in strata)
    # |T| <= A, E|T| <= E[A] for a signed contribution T and gains A.
    # Round the bound up to an integer to simplify the displayed proof.
    b=max(w+(a+n-1)//n for n,w,a in strata)
    exponent=F(3*u*u,2*(3*v+b*u)) if u>0 else F()
    # exp(x) exceeds this polynomial for x>0. Failure means inconclusive.
    partial=sum((exponent**j/F(factorial(j)) for j in range(10)),F())
    return dict(gains=g,recovered_lower=r,credit_lower=u,penalty=cost,
                flag_lower=u-cost,variance_upper=v,draw_upper=b,
                exponent_lower=str(exponent),tail_upper=str(min(F(1),2/partial)),
                empirical_majority=bool(u>0 and partial>2*denominator),
                flag_majority=bool(u>cost))


def prior(report,cutoff=80):
    """An additional union bound for net contrasts D and N on the same family."""
    assert type(cutoff) is int and cutoff>=1
    panels=report["panels"]
    evaluation=panels["evaluation"]
    groups=[]
    for tag,width in (("single",4),("two",8),("U",4)):
        p=panels[tag]
        assert p["pairs"]*width==p["n"]["all"]
        groups.append((p["pairs"],width,p["contrasts"]["Hard-111"]["all"]["win"]))
    assert sum(n for n,_,_ in groups)==evaluation["pairs"]==557
    assert sum(n*w for n,w,_ in groups)==evaluation["n"]["all"]==3132
    flags=[evaluation["flags"][a] for a in ("111","Z","Hard")]
    w=evaluation["contrasts"]["Z-Hard"]["all"]["loss"]
    m=majority(groups,w,flags)
    assert m["gains"]==evaluation["contrasts"]["Hard-111"]["all"]["win"]
    out={}
    for label,name in (("D","Hard-111"),("A","Z-Hard")):
        q=report["family"][name+".all"]
        x=evaluation["contrasts"][name]["all"]
        assert q["net"]==[x["net"],x["low"],x["high"]]
        hist=[Counter(dict(v)) for v in q["histograms"]]
        assert [sum(h.values()) for h in hist]==[n for n,_,_ in groups]
        assert sum(a*c for h in hist for a,c in h.items())==x["net"]
        mass=law(hist)
        den=sum(mass.values())
        assert den==q["total"]==prod(n**n for n,_,_ in groups)
        tail=sum(c for a,c in mass.items() if abs(a-x["net"])>=cutoff)
        out[label]=dict(net=x["net"],low=x["low"],tail=tail,total=den,
                        below_target=bool(360*tail<den))
    d,a=out["D"],out["A"]
    assert d["total"]==a["total"]
    net=d["net"]+2*a["net"]
    low=d["low"]+2*a["low"]
    result=dict(cutoff=cutoff,N=net,flag_lower=low,D=d,A=a,
                empirical_lower=net-3*(cutoff-1),
                empirical_net=net>3*(cutoff-1) and 180*(d["tail"]+a["tail"])<d["total"])
    return dict(C=m,net=result)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    print(json.dumps(prior(json.loads(p.parse_args().summary.read_bytes())),indent=2,sort_keys=True))
