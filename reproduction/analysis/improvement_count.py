"""Count strict improvements by sampling group with the two grades kept separate."""
from collections import Counter
import json
from pathlib import Path
import overlap_audit as linked
import release_bounds as lower
from . import alignment as ref


def released(rows):
    z=linked.audit(rows)
    ref.check(ref.p.audit(rows),z)
    w,pairs=linked.validate(rows,"full")
    first={k:v for k,v in z["releases"].items() if k in ("U","P","L")}
    tracked={}
    counts={}
    for r in lower.INFO:
        data=lower.build(rows,"full",r)
        text=json.dumps(data,allow_nan=False)
        report=lower.evaluate(json.loads(text))
        assert w==report["widths"] and report["groups"]==z["groups"] and report["requests"]==z["requests"]
        assert (report["H_low"],report["H_high"],report["delta"])==(z["low"]["H"],z["high"]["H"],z["delta"])
        for g,x in enumerate(data["groups"]):
            one=lower.group(x,r)
            # Independently discard record order inside both tables.
            for h in ("low","high"):
                if "gains" in x[h]:x[h]["gains"].reverse()
            assert lower.group(x,r)==one
        assert lower.evaluate(data)==report
        # Erase original group labels and change the physical row order.
        groups={v:i for i,v in enumerate(sorted({y[0] for y in rows},reverse=True))}
        changed=[(str(groups[q]),key if r!="U" else None,trial,*grades)
                 for q,key,trial,*grades in reversed(rows)]
        assert lower.build(changed,"bo" if r!="U" else "none",r)==json.loads(text)
        if r=="K":
            counts=Counter(x["common_count"] for x in data["groups"])
        tracked[r]={k:report[k] for k in ("S","E","direction_S","direction_E")}
    for k in ("P","L"):
        tracked[k]={t:first[k][t] for t in tracked["U"]}
    assert all(first["U"][k]==t for k,t in tracked["U"].items())
    if z["binary"]:assert tracked["K"]==tracked["P"]
    for c in ("S","E"):
        linked.validate_ranges({k:d[c] for k,d in tracked.items()})
    assert sum(counts.values())==z["groups"]
    assert sum(v*k for k,v in counts.items())==sum(x[3]>x[0] and y[3]>y[0]
           for a,b in pairs for x,y in zip(a,b,strict=True))
    return dict(binary=z["binary"],widths=w,groups=z["groups"],requests=z["requests"],
                histogram={str(k):counts[k] for k in sorted(counts)},
                improved_both=sum(k*v for k,v in counts.items()),
                positive_groups=sum(counts.values())-counts[0],delta=z["delta"],releases=tracked)


def summary(rows):
    assert len(rows)==16
    order="UFKPL"
    out={}
    for i,k in enumerate(order):
        c={}
        for measure in ("S","E"):
            signs=Counter(v["releases"][k]["direction_"+measure] for v in rows.values())
            c[measure]={s:signs[s] for s in ("+","-","open","zero")}
        if i:
            c["strictly_narrower"]=sum(v["releases"][order[i-1]]["S"]!=v["releases"][k]["S"]
                                       for v in rows.values())
        out[k]=c
    return out


def evaluate(folder=None):
    out={f:{} for f in ("score","exact")}
    for k in ref.p.RATES+ref.p.EXPANDED:
        sub,mod=("receipts",ref.p.receipt_rates) if k in ref.p.EXPANDED else ("rates",ref.p.rates)
        source=mod.read(((Path(folder)/sub) if folder is not None else mod.DATA)/(k+".json.gz"))
        assert source["name"]==k and source["columns"]==list(ref.p.rates.ARMS)
        for grade in out:
            for path in ref.study.TAGS:
                out[grade][k+"."+path]=released(list(ref.p.yield_rows(source,grade,path)))
    return {k:dict(tables=ref.convert(t),summary=summary(t)) for k,t in out.items()}


if __name__=="__main__":
    import argparse
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path)
    args=p.parse_args()
    print(json.dumps(evaluate(args.data),indent=2,allow_nan=False))
