"""Value a previously corrected request at w >= 1 and any other at one.

Fixed evaluation records. Positive values favor Keep over 101.
The weight changes the score only. No model call or policy selection uses it.
"""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
import json
from . import mass11 as menu


def limits(pairs):
    """Return attainable componentwise extremes for (difference, difference on gains)."""
    pairs=tuple(pairs)
    options={(d,d*g) for d,g in pairs}
    if not options or any(d not in (-1,0,1) or g not in (0,1) for d,g in pairs):
        raise ValueError("expected a nonempty set of binary outcomes")
    a,b=zip(*options)
    lo,hi=(min(a),min(b)),(max(a),max(b))
    assert lo in options and hi in options
    return lo,hi


def contribution(b,o,keep,other):
    return keep-other,int(b<o)


def summarize(rows,col):
    """Retain one grade per call even when a marked baseline changes eligibility."""
    indices=(menu.B,menu.O,col,menu.R)
    assert len(set(indices))==4
    sums=Counter()
    pairs=set()
    support=Counter()
    for r in rows:
        assert r.tag!="familiar" and r.tag in menu.TAGS
        pairs.add((r.tag,r.pair))
        y=tuple(r.y[i] for i in indices)
        choices=[(0,1) if r.flags[i] else (r.y[i],) for i in indices]
        feasible={contribution(*a) for a in product(*choices)}
        support[len(feasible)]+=1
        d,g=contribution(*y)
        assert g==r.gain and (d,g) in feasible
        (l0,l1),(h0,h1)=limits(feasible)
        sums.update(all=d,gain=d*g,lo_all=l0,lo_gain=l1,hi_all=h0,hi_gain=h1)
        # Independently evaluate at the example values and retain both attainable endpoints.
        for w in (1,2,3):
            values=[change*(1+(w-1)*mask) for change,mask in feasible]
            assert min(values)==l0+(w-1)*l1 and max(values)==h0+(w-1)*h1
    return dict(requests=sum(support.values()),pairs=len(pairs),
                support={str(i):n for i,n in sorted(support.items())},
                observed=[sums["all"],sums["gain"]],
                low=[sums["lo_all"],sums["lo_gain"]],
                high=[sums["hi_all"],sums["hi_gain"]])


def weighted(coefficients,weight):
    w=Fraction(weight)
    if w<1:raise ValueError("use a gain value of at least one")
    return {k:str(coefficients[k][0]+(w-1)*coefficients[k][1]) for k in ("observed","low","high")}


def analyze(root=menu.ROOT):
    records=list(menu.rows(root))
    settings,_=menu.choose([r for r in records if r.tag=="familiar"])
    assert settings[0]==settings[1]==288
    evaluation=[r for r in records if r.tag!="familiar"]
    block=summarize(evaluation,menu.MASS.index(settings[0]))
    assert block["requests"]==3132 and block["pairs"]==557
    assert all(block["low"][j]<=block["observed"][j]<=block["high"][j] for j in (0,1))
    thresholds={}
    for key in ("observed","high"):
        total,gain=block[key]
        assert total>0 and gain<0
        cross=1-Fraction(total,gain)
        assert weighted(block,cross)[key]=="0"
        thresholds[key]=str(cross)
    assert all(v<0 for v in block["low"])
    return dict(weight_on_prediction=settings[0],evaluation=block,
                tie=thresholds,examples={str(w):weighted(block,w) for w in (1,2,3)})


def main():
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight",help="relative value of successes on gains, e.g. 3, 2.5 or 5/2")
    args=parser.parse_args()
    result=analyze()
    if args.weight is not None:
        try:
            result["at_weight"]=weighted(result["evaluation"],args.weight)
            result["weight"]=str(Fraction(args.weight))
        except (ValueError,ZeroDivisionError) as exc:
            parser.error(str(exc))
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
