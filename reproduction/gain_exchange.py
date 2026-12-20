"""Decompose a change in recovery ranking when only the anchors change.

Use an eight-column grade grid. Report the unweighted threshold mass and the
equally weighted group means in points for each of the two control pairings.
"""
import argparse
import csv
from fractions import Fraction as F
import json

from role_compare import convert
from switch_effects import full_file


PAIRS={"QP":(0,5,1,4),"PQ":(2,7,3,6)}
STATES=("kept","lost","added")
FIELDS=("gain","M_only","C_only","net")


def amounts(lo,hi,m,c):
    """Integrate gain and the two exclusive successes over (lo, hi]."""
    a=max(F(0),min(m,hi)-max(c,lo))
    b=max(F(0),min(c,hi)-max(m,lo))
    return max(F(0),hi-lo),a,b,a-b


def summarize(rows):
    rows=list(rows)
    if not rows:raise ValueError("empty panel")
    if sum(r[3] for r in rows)!=100:raise ValueError("group weights must sum to 100")
    out={"records":len(rows),"groups":len({r[0] for r in rows})}
    for label,(base,joint,left,right) in PAIRS.items():
        keys=(*STATES,"ordinary","fixed")
        stats={unit:{key:dict.fromkeys(FIELDS,F(0)) for key in keys}
               for unit in ("mass","points")}
        for _,_,_,weight,y in rows:
            old=(y[0],y[7])
            new=(y[base],y[joint])
            common=(max(old[0],new[0]),min(old[1],new[1]))
            measures={k:amounts(*v,y[left],y[right]) for k,v in
                      (("ordinary",old),("fixed",new),("kept",common))}
            for k,v in measures.items():
                for name,t in zip(FIELDS,v):
                    stats["mass"][k][name]+=t
                    stats["points"][k][name]+=weight*t
        for u in stats.values():
            for field in FIELDS:
                u["lost"][field]=u["ordinary"][field]-u["kept"][field]
                u["added"][field]=u["fixed"][field]-u["kept"][field]
            for e in u.values():
                assert e["net"]==e["M_only"]-e["C_only"]
                assert e["gain"]>=e["M_only"]+e["C_only"]
                assert min(e["M_only"],e["C_only"])>=0
        out[label]=stats
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("full",help="CSV from factor_example.py --export full")
    p.add_argument("--exact",action="store_true",help="report exact rational strings")
    a=p.parse_args()
    try:
        with open(a.full,encoding="utf-8-sig",newline="") as f:
            out=summarize(full_file(f))
        print(json.dumps(out,default=lambda x:convert(x,a.exact),allow_nan=False,indent=2))
    except (OSError,ValueError,OverflowError,csv.Error) as e:
        p.error(str(e))
