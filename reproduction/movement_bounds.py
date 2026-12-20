"""Bound changes of recovery state from two summaries without cross-start request links.

The same questions, grades for B and O, and weights must already have been
verified. Equal totals cannot certify those conditions. All arithmetic on
supplied finite decimal grades and released totals is rational.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction as F
import json
from pathlib import Path

from recovery_audit import match,read_csv

ZERO=F(0)


def require(test,message):
    if not test:raise ValueError(message)


def histogram(g,m,c,both):
    """Convert total and joint successes on gains into the four mutually exclusive states."""
    z=(g-m-c+both,c-both,m-both,both)
    require(min(z)>=0,"joint and marginal totals disagree")
    return z


def grade(values):
    b,m,c,o=[F(str(x)) for x in values]
    require(all(0<=v<=1 for v in (b,m,c,o)),"grade out of range")
    def length(x):return max(ZERO,min(x,o)-b)
    return length(o),length(m),length(c),length(min(m,c))


def summarize(rows,states=False):
    """Keep raw sums within a group and the original group size, including non-gains."""
    rows=list(rows)
    widths,_,_=match(rows)
    require(len(widths)==1,"expected one width")
    by={}
    for group,_,_,*values in rows:
        fields=grade(values)
        x=by.setdefault(group,Counter())
        x["size"]+=1
        for k,v in zip(("gain","M","C","both"),fields,strict=True):
            if states or k!="both":x[k]+=v
    return dict(width=widths[0],states=states,
        groups={g:{k:v if k=="size" else str(v) for k,v in b.items()} for g,b in by.items()})


def unpack(x):
    require(type(x) is dict and set(x)=={"width","states","groups"},"incorrect summary fields")
    require(type(x["width"]) is int and x["width"]>0 and type(x["states"]) is bool,"invalid width or mode")
    require(type(x["groups"]) is dict and x["groups"],"no groups")
    fields=["gain","M","C"]+(["both"] if x["states"] else [])
    table={}
    for key,row in x["groups"].items():
        require(type(key) is str and key and key.strip()==key,"invalid group")
        require(type(row) is dict and set(row)==set(fields)|{"size"},"invalid group fields")
        size=row["size"]
        require(type(size) is int and size>0,"invalid group size")
        require(all(type(row[k]) in (str,int) for k in fields),"use integers or fraction strings")
        vals=tuple(F(row[k]) for k in fields)
        g,m,c=vals[:3]
        require(0<=g<=size and 0<=m<=g and 0<=c<=g,"invalid success total")
        if x["states"]:histogram(*vals)
        table[key]=(size,vals)
    return table


def two(g,a,b,c,d):
    """The M successes are a,b and the C successes are c,d. The intersection is withheld."""
    require(all(0<=x<=g for x in (a,b,c,d)),"infeasible success totals")
    lower=max(abs(a-b),abs(c-d))
    upper=min(g,min(a+b,2*g-a-b)+min(c+d,2*g-c-d))
    assert 0<=lower<=upper<=g
    return lower,upper


def four(x,y):
    """Sharp under a release of two histograms with divisible mass and no other constraints."""
    require(len(x)==len(y)==4 and min(x)>=0 and min(y)>=0 and sum(x)==sum(y),
            "infeasible marginal histograms")
    g=sum(x)
    lower=sum(max(ZERO,a-b) for a,b in zip(x,y,strict=True))
    upper=g-max(ZERO,max(a+b-g for a,b in zip(x,y,strict=True)))
    assert 0<=lower<=upper<=g
    return lower,upper


def limits(x,y):
    require(len(x)==len(y) in (3,4) and x[0]==y[0],"gain totals or modes disagree")
    g,m,c=x[:3]
    u,v=y[1:3]
    out={"two":two(g,m,u,c,v)}
    if len(x)==4:
        out["four"]=four(histogram(*x),histogram(*y))
        assert out["two"][0]<=out["four"][0]<=out["four"][1]<=out["two"][1]
    return out


def total(rows):
    return tuple(sum(col,ZERO) for col in zip(*rows,strict=True))


def bounds(first,second):
    """All outputs use the original full denominator. Group contributions add in point units."""
    a=unpack(first)
    b=unpack(second)
    require((first["width"],first["states"])==(second["width"],second["states"]),"width or mode changed")
    require(a.keys()==b.keys(),"group set changed")
    left=[];right=[];parts=[];rows=0
    for group in a:
        n,x=a[group]
        m,y=b[group]
        require(n==m,"group size changed")
        require(x[0]==y[0],"group gain changed")
        rows+=n
        w=F(100,len(a)*n)
        left.append(tuple(v*w for v in x))
        right.append(tuple(v*w for v in y))
        parts.append(limits(left[-1],right[-1]))
    pooled=limits(total(left),total(right))
    groupwise={k:total([t[k] for t in parts]) for k in pooled}
    for k,band in groupwise.items():
        assert pooled[k][0]<=band[0]<=band[1]<=pooled[k][1]
    return dict(groups=len(a),records=rows,width=first["width"],gain=total(left)[0],
                pooled=pooled,grouped=groupwise)


def unique(items):
    require(len(items)==len(dict(items)),"duplicate field")
    return dict(items)


def main():
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize",type=Path,help="produce one JSON summary from a seven-column CSV")
    parser.add_argument("--states",action="store_true",help="include joint success in the new summary")
    parser.add_argument("files",nargs="*",type=Path,help="two JSON summary files")
    a=parser.parse_args()
    try:
        if a.summarize:
            require(not a.files,"supply a single CSV with --summarize")
            with a.summarize.open(encoding="utf-8-sig",newline="") as f:
                result=summarize(read_csv(f),a.states)
        else:
            require(len(a.files)==2 and not a.states,"supply two summaries or --summarize FILE")
            result=bounds(*(json.loads(v.read_bytes(),object_pairs_hook=unique) for v in a.files))
            result["units"]="points over all groups"
            result["scope"]="Requires identical inputs and anchors. Divisible mass, no threshold constraints."
        print(json.dumps(result,sort_keys=True,indent=2,default=float,allow_nan=False))
    except (OSError,ValueError,ZeroDivisionError,OverflowError,csv.Error) as err:parser.error(str(err))


if __name__=="__main__":main()
