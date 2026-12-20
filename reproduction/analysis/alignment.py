"""Unlinked bounds on the original four collections at their two endpoints."""
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import overlap_audit as links
from . import portable_panels as p
from . import recovery_across as study


def convert(v):
    if isinstance(v,dict):
        return {k:convert(a) for k,a in v.items()}
    if isinstance(v,(list,tuple)):
        return [convert(a) for a in v]
    if isinstance(v,Fraction):
        return float(v)
    return v


def check(panel,z):
    assert (z["groups"],z["requests"],z["widths"],z["binary"]) == (
        panel["groups"],panel["requests"],panel["widths"],panel["binary"])
    for w,label in zip(z["widths"],("low","high"),strict=True):
        q=panel["levels"][str(w)]
        p.close(float(z[label]["G"]),q["strata"]["gain"]["mass"])
        p.close(float(z[label]["H"]),q["on_gains"])
    l = z["releases"]["L"]
    a = panel["change"]
    p.close(float(z["overlap"]),a["common"])
    p.close(float(l["S"][0]),a["same_gains"])
    p.close(float(l["E"][0]),a["entering"]+a["leaving"])
    p.close(float(z["delta"]),a["net"])


def summarize(rows):
    assert len(rows)==16
    total={}
    for i,key in enumerate("QAUPL"):
        block={}
        for term in ("S","E"):
            histogram=Counter(row["releases"][key]["direction_"+term] for row in rows.values())
            assert sum(histogram.values())==16
            block[term]={k:histogram[k] for k in ("+","-","zero","open")}
        if i:
            prior="QAUPL"[i-1]
            block["strictly_narrower"]=sum(row["releases"][prior]["S"]!=row["releases"][key]["S"]
                                            for row in rows.values())
        total[key]=block
    return total


def evaluate(folder=None):
    results={"score":{},"exact":{}}
    for panel,size in zip(study.BASES,study.SIZES,strict=True):
        reader_module = p.receipt_rates if panel=="rktrain" else p.rates
        sub = "receipts" if panel=="rktrain" else "rates"
        directory = Path(folder)/sub if folder is not None else reader_module.DATA
        original = None
        for reader in ("3","7"):
            slug = panel+reader
            x = reader_module.read(directory/(slug+".json.gz"))
            assert x["name"]==slug and x["groups"]==size
            assert x["columns"]==list(p.rates.ARMS) and x["rates"]==list(p.rates.RATES)
            ids=[tuple(r[k] for k in ("group","annotated","slot")) for r in x["examples"]]
            if original is None:original=ids
            assert ids==original and all(r["slot"] in (0,1) for r in x["examples"])
            for grade in results:
                for path in study.TAGS:
                    rows=list(p.yield_rows(x,grade,path))
                    z=links.audit(rows)
                    check(p.audit(rows),z)
                    assert len(rows)==2*z["requests"]==2*len(ids)
                    z["wrong_side"]=sum(y!=s for _,y,s in ids)
                    results[grade][slug+"."+path]=z
    # Summarize before converting rational endpoints to decimal numbers.
    return {field:dict(summary=summarize(data),tables=convert(data))
            for field,data in results.items()}


if __name__=="__main__":
    import argparse
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path)
    args=parser.parse_args()
    print(json.dumps(evaluate(args.data),indent=2,allow_nan=False))
