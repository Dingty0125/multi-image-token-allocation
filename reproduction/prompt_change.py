"""Audit how changing the wording alters control comparisons on ordinary gains.

Read two CSV files of group, request, width and eight grades 000 to 111.
Rows are aligned by request. Every group has equal total weight. Partial
grades use the same threshold in all calls of both files.
"""
import argparse
import csv
from fractions import Fraction as F
import json

from role_compare import convert
from switch_effects import full_file

MASKS={"PP":(3,4),"QQ":(1,6),"QP":(1,4),"PQ":(3,6)}
SETS=("kept","arrivals","departures","neither")
NAMES=("B","O","gain","loss",*MASKS,"D")


def terms(y):
    b,o=y[0],y[7]
    g=(1-b)*o
    q={k:g*(y[m]-y[c]) for k,(m,c) in MASKS.items()}
    return dict(B=b,O=o,gain=g,loss=b*(1-o),**q,D=q["QQ"]-q["PP"])


def unit():
    totals={k:dict.fromkeys(NAMES,F(0)) for k in ("before","after")}
    parts={k:dict.fromkeys(("size","before","after","change"),F(0)) for k in SETS}
    return dict(**totals,parts=parts)


def indexed(rows):
    items={}
    for group,key,width,weight,y in rows:
        if key in items:raise ValueError("duplicate request")
        if len(y)!=8 or not all(0<=v<=1 for v in y):raise ValueError("invalid grades")
        items[key]=((group,width,weight),y)
    if not items:raise ValueError("empty panel")
    if sum(v[0][2] for v in items.values())!=100:raise ValueError("invalid group weights")
    return items


def compare(first,second):
    a,b=indexed(first),indexed(second)
    if set(a)!=set(b):raise ValueError("unmatched requests")
    result={"records":len(a),"groups":len({t[0][0] for t in a.values()}),
            "width":next(iter(a.values()))[0][1],"mass":unit(),"points":unit()}
    for key,(meta,u) in a.items():
        other,v=b[key]
        if meta!=other or meta[1]!=result["width"]:raise ValueError("group, weight or width changed")
        # Pass threshold t iff t <= score. The right endpoint represents its
        # whole interval, including ties. No separate linking by threshold.
        cuts=sorted({F(0),F(1),*u,*v})
        for lo,hi in zip(cuts,cuts[1:]):
            x,y=[terms([int(z>=hi) for z in row]) for row in (u,v)]
            label={(1,1):"kept",(0,1):"arrivals",(1,0):"departures",(0,0):"neither"}[x["gain"],y["gain"]]
            for m,w in (("mass",hi-lo),("points",(hi-lo)*meta[2])):
                out=result[m]
                row=out["parts"][label]
                row["size"]+=w
                for line,z in (("before",x),("after",y)):
                    for k in NAMES:out[line][k]+=w*z[k]
                    row[line]+=w*z["D"]
                row["change"]+=w*(y["D"]-x["D"])
    for mode,n in (("mass",len(a)),("points",100)):
        out=result[mode]
        for name in ("before","after"):
            d=out[name]
            assert d["O"]-d["B"]==d["gain"]-d["loss"]
            assert d["PP"]+d["QQ"]==d["QP"]+d["PQ"]
            assert d["D"]==sum(z[name] for z in out["parts"].values())
        change={k:out["after"][k]-out["before"][k] for k in NAMES}
        change["advantage"]=change["O"]-change["B"]
        assert sum(z["size"] for z in out["parts"].values())==n
        assert sum(z["change"] for z in out["parts"].values())==change["D"]
        out["change"]=change
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--exact",action="store_true",help="write rational values as strings")
    args=p.parse_args()
    try:
        with open(args.before,encoding="utf-8-sig",newline="") as f,open(args.after,encoding="utf-8-sig",newline="") as g:
            data=compare(full_file(f),full_file(g))
        print(json.dumps(data,default=lambda x:convert(x,args.exact),allow_nan=False,indent=2))
    except (OSError,ValueError,OverflowError,csv.Error) as e:
        p.error(str(e))
