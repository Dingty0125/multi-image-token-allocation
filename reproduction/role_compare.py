"""Compare P, V, D and Q on linked corrections. Use one seven-column CSV per mask."""
from collections import Counter
from decimal import Decimal,InvalidOperation
from fractions import Fraction as F
import csv
import os
import sys
import argparse
import json
from recovery_audit import match,read_csv


MODES="PVDQ"
DIFFS=("Q-V","D-P","Q-D","V-P")
VALUES=(0,-1,1,0)


def grade(text,row):
    try:
        value=Decimal(str(text))
    except InvalidOperation as e:
        raise ValueError(f"invalid grade in row {row}") from e
    if not value.is_finite() or not 0<=value<=1:
        raise ValueError(f"grade outside [0,1] in row {row}")
    if not value:return F(0)
    digits=sys.get_int_max_str_digits() or sys.int_info.default_max_str_digits
    if -value.as_tuple().exponent>=digits:
        raise ValueError(f"grade exceeds the decimal conversion limit in row {row}")
    return F(value)


def grid(rows):
    rows=list(rows)
    widths,_,_=match(rows)
    if len(widths)!=1:raise ValueError("use a single width in each file")
    data={}
    for line,(group,uid,width,b,m,c,o) in enumerate(rows,1):
        data[uid]=(group,tuple(grade(k,line) for k in (b,m,c,o)))
    return widths[0],data


def load(files):
    if len(files)!=4:raise ValueError("supply P,V,D,Q in order")
    tables={}
    for tag,rows in zip(MODES,files,strict=True):
        w,tab=grid(rows)
        if tag=="P":width=w
        if width!=w:raise ValueError("width changed")
        if tag!="P" and tab.keys()!=tables["P"].keys():
            raise ValueError("request identifiers changed")
        tables[tag]=tab
    return width,tables


def compare(files,exchange=None):
    width,tables=load(files)
    if exchange is not None:
        if (width,tables)!=load(exchange):
            raise ValueError("a repeated grade, group, width or request changed")
    sizes=Counter(g for g,_ in tables["P"].values())
    joint=Counter()
    gain=F(0)
    levels=dict.fromkeys(MODES,F(0))
    overall=dict.fromkeys(MODES,F(0))
    for uid,(group,(b,_,_,o)) in tables["P"].items():
        weight=F(1,len(sizes)*sizes[group])
        states=[]
        for key in MODES:
            g,(b1,m,c,o1)=tables[key][uid]
            if g!=group:raise ValueError("sampling group changed")
            if (b1,o1)!=(b,o):raise ValueError("B or O changed at a matched request")
            states.append((m,c))
            overall[key]+=100*weight*(m-c)
        if o<=b:continue
        gain+=weight*(o-b)
        # Each grade passes thresholds up to and including its value.
        boundaries=sorted({b,o,*(v for pair in states for v in pair if b<v<o)})
        for left,right in zip(boundaries,boundaries[1:]):
            cell=tuple(2*int(m>=right)+int(c>=right) for m,c in states)
            joint[cell]+=weight*(right-left)
        for tag,(m,c) in zip(MODES,states,strict=True):
            levels[tag]+=100*weight*(min(o,max(m,b))-min(o,max(c,b)))
    assert gain==sum(joint.values())
    def total(test):
        return 100*sum((mass for cell,mass in joint.items() if test(*cell)),F(0))
    for i,key in enumerate(MODES):
        assert levels[key]==100*sum(VALUES[cell[i]]*mass for cell,mass in joint.items())
    def with_diffs(x):
        return x|{k:x[k[0]]-x[k[2]] for k in DIFFS}
    all_terms=with_diffs(overall)
    outside=with_diffs({k:overall[k]-levels[k] for k in MODES})
    contrasts={k:levels[k[0]]-levels[k[2]] for k in DIFFS}
    assert all(all_terms[k]==v+outside[k] for k,v in (levels|contrasts).items())
    assert contrasts["Q-V"]+contrasts["V-P"]==contrasts["Q-D"]+contrasts["D-P"]==levels["Q"]-levels["P"]
    changed=total(lambda p,v,d,q:p!=q)
    visual=total(lambda p,v,d,q:p!=q and (v,d)==(p,q))
    other=total(lambda p,v,d,q:p!=q and (v,d)==(q,p))
    stable=100*gain-changed
    departures=total(lambda p,v,d,q:p==q and (v!=p or d!=p))
    dv=total(lambda p,v,d,q:p==q and v!=p)
    dd=total(lambda p,v,d,q:p==q and d!=p)
    assert max(dv,dd)<=departures<=min(dv+dd,stable)
    return dict(width=width,groups=len(sizes),requests=len(tables["P"]),
                unit="points over all groups",gain=100*gain,levels=levels,contrasts=contrasts,
                overall=all_terms,outside=outside,
                different=dict(total=changed,visual=visual,other=other,rest=changed-visual-other),
                same=dict(total=stable,V=dv,D=dd,either_departs=departures),exchange_checked=exchange is not None,
                joint={"".join(map(str,k)):100*joint[k] for k in sorted(joint)})


def from_paths(paths):
    for p in paths:
        try:
            with open(p,encoding="utf-8-sig",newline="") as f:
                reader=read_csv(f)
                rows=[]
                try:
                    for row in reader:rows.append(row)
                except (ValueError,csv.Error) as e:
                    raise ValueError(f"near data row {len(rows)+1}. {e}") from e
            grid(rows)
        except ValueError as e:
            raise ValueError(f"{p} — {e}") from e
        yield rows


def convert(value,exact):
    if exact:
        try:return str(value)
        except ValueError as e:raise ValueError("fraction exceeds the integer output limit") from e
    v=float(value)
    if v==0 and value:
        raise ValueError("nonzero result too small for float output, use --exact")
    return v


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",nargs=4,metavar="CSV",help="P V D Q")
    parser.add_argument("--exchange",nargs=4,metavar="CSV",help="require identical repeated readings")
    parser.add_argument("--exact",action="store_true",help="return fractions as strings")
    args=parser.parse_args()
    try:
        if args.exchange and any(os.path.samefile(p,q) for p in args.files for q in args.exchange):
            raise ValueError("supply separate primary and exchange files")
        repeated=list(from_paths(args.exchange)) if args.exchange else None
        result=compare(list(from_paths(args.files)),repeated)
        print(json.dumps(result,default=lambda x:convert(x,args.exact),indent=2,allow_nan=False))
    except (OSError,ValueError,OverflowError) as error:
        parser.error(str(error))
