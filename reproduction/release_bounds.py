"""Release unordered gain records and bound shared changes without request identifiers."""
import argparse
import csv
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import overlap_audit as audit

require = audit.require
INFO = ("U","F","K")
EXTRA = {"U":set(), "F":{"any_common"}, "K":{"common_count"}}


def clip(x):
    b,m,c,o = x
    return b,max(b,min(o,m)),max(b,min(o,c)),o


def gain(x):
    return x[3] > x[0]


def pack(a,b,release):
    """Discard non-gains, identifiers and order; preserve the measured group size."""
    require(len(a)==len(b) and len(a)>0, "two equal-sized nonempty groups required")
    require(release in INFO, "unknown release")
    out = dict(n=len(a))
    for key,side in (("low",a),("high",b)):
        kept = sorted(clip(row) for row in side if gain(row))
        if all(val in (0,1) for row in kept for val in row):
            labels = [m-c for _,m,c,_ in kept]
            out[key] = {"labels":[labels.count(i) for i in (-1,0,1)]}
        else:
            out[key] = {"gains":[list(map(str,t)) for t in kept]}
    if release!="U":
        j = sum(gain(x) and gain(y) for x,y in zip(a,b,strict=True))
        if release=="K":out["common_count"]=j
        else:out["any_common"]=bool(j)
    return out


def build(rows,mode,release):
    require(release=="U" or mode in ("bo","full"), "F and K require linked B,O grades")
    widths,pairs = audit.validate(rows,mode)
    tables = [pack(a,b,release) for a,b in pairs]
    return dict(version=1,information=release,widths=widths,
                groups=sorted(tables,key=lambda x:json.dumps(x,sort_keys=True)))


def decode(side,n):
    require(isinstance(side,dict), "invalid width table")
    if set(side)=={"labels"}:
        v=side["labels"]
        require(isinstance(v,list) and len(v)==3 and
                all(type(z) is int and z>=0 for z in v) and sum(v)<=n,
                "invalid counts for minus, zero, plus")
        # Either type of neutral label has zero integrand on the full gain interval.
        return [(0,0,1,1)]*v[0]+[(0,0,0,1)]*v[1]+[(0,1,0,1)]*v[2]
    require(set(side)=={"gains"} and isinstance(side["gains"],list)
            and len(side["gains"])<=n, "invalid number of gains")
    out=[]
    for row in side["gains"]:
        require(isinstance(row,list) and len(row)==4 and all(type(z) is str for z in row),
                "supply four fractional grade strings")
        try:x=tuple(F(z) for z in row)
        except (ValueError,ZeroDivisionError) as error:
            raise ValueError("invalid rational grade") from error
        require(0<=x[0]<x[3]<=1 and x==clip(x), "expected clipped positive gains")
        out.append(x)
    return out


def fixed(cost,a,b,j):
    """Min/max cost of j disjoint real edges. Forbid all dummy-to-dummy matches."""
    require(0<=j<=min(a,b), "infeasible requested number of improvements")
    if not j:return 0,0
    size = a+b-j
    peak = max(abs(v) for row in cost for v in row)
    penalty = 1+2*size*peak
    def solve(sign):
        c = [[sign*v for v in row]+[0]*(a-j) for row in cost]
        c.extend([[0]*b+[penalty]*(a-j) for _ in range(b-j)])
        value = audit.minimum(c)
        require(-j*peak<=value<=j*peak, "invalid match cost")
        return sign*value
    return solve(1),solve(-1)


def conditional(x,y,js):
    """Extrema for each feasible strict-improvement count among the two positive sets."""
    if all(z in (0,1) for side in (x,y) for row in side for z in row):
        def sums(side):
            v = sorted(m-c for _,m,c,_ in side)
            out=[0]
            for h in v:out.append(out[-1]+h)
            return out
        low,high=sums(x),sums(y)
        for j in js:
            yield (high[j]-(low[-1]-low[len(x)-j]), high[-1]-high[len(y)-j]-low[j])
    else:
        cost=[[audit.shared(i,h) for h in y] for i in x]
        for j in js:yield fixed(cost,len(x),len(y),j)


def group(record,release):
    require(isinstance(record,dict) and set(record)=={"n","low","high"}|EXTRA[release],
            "invalid group schema")
    n=record["n"]
    require(type(n) is int and n>0, "positive integer group size required")
    x,y = [decode(record[k],n) for k in ("low","high")]
    first,last = max(0,len(x)+len(y)-n),min(len(x),len(y))
    if release=="K":
        target=record["common_count"]
        require(type(target) is int and first<=target<=last, "invalid improvement count")
        first=last=target
    elif release=="F":
        any_shared=record["any_common"]
        require(type(any_shared) is bool, "improvement flag must be boolean")
        if any_shared:first=max(first,1)
        else:last=0
        require(first<=last, "infeasible improvement flag")
    choices=list(conditional(x,y,range(first,last+1)))
    h0,h1=[sum(m-c for _,m,c,_ in side) for side in (x,y)]
    lower=min(v[0] for v in choices)
    upper=max(v[1] for v in choices)
    return (F(h0,n),F(h1,n),F(lower,n),F(upper,n))


def evaluate(data):
    require(isinstance(data,dict) and set(data)=={"version","information","widths","groups"}
            and type(data["version"]) is int and data["version"]==1,"expected version 1")
    release=data["information"]
    require(release in INFO, "invalid release")
    w=data["widths"]
    require(isinstance(w,list) and len(w)==2 and all(type(t) is int for t in w)
            and 0<w[0]<w[1], "expected two ordered widths")
    groups=data["groups"]
    require(isinstance(groups,list) and len(groups)>0, "missing sampling groups")
    pieces=[group(r,release) for r in groups]
    h0,h1,lo,hi=[sum(v,F(0))/len(groups) for v in zip(*pieces,strict=True)]
    change=h1-h0
    s=(lo,hi)
    e=(change-hi,change-lo)
    require(lo<=hi,"invalid extrema")
    return dict(information=release, widths=w, groups=len(groups),
                requests=sum(r["n"] for r in groups),
                weighting="equal groups, equal requests within each",
                H_low=h0,H_high=h1,delta=change,S=s,E=e,
                direction_S=audit.direction(s),direction_E=audit.direction(e))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    write=sub.add_parser("make",help="write a summary of the two-width CSV to standard output")
    write.add_argument("csv",type=Path)
    write.add_argument("release",choices=INFO,help="U unordered, F add flag, K add count")
    read=sub.add_parser("read",help="evaluate a summary without original records")
    read.add_argument("summary",type=Path)
    args=p.parse_args()
    try:
        if args.command=="make":
            with args.csv.open(encoding="utf-8-sig",newline="") as f:
                out=build(*audit.csv_rows(f),args.release)
        else:
            out=evaluate(json.loads(args.summary.read_text(encoding="utf-8")))
    except (OSError,ValueError,csv.Error) as err:
        p.error(str(err))
    json.dump(out,sys.stdout,indent=2,default=str,allow_nan=False)
    print()


if __name__=="__main__":main()
