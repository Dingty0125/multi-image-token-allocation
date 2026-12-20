"""Compare marginal grade changes with six linked P/Q readings or a complete grid."""
from collections import Counter
from fractions import Fraction as F
import argparse
import csv
import json

from anchor_screen import checked_grade, linked
from factor_example import FULL, COLUMNS
from role_compare import convert, from_paths

BIT={"K":4,"J":2,"S":1}
PAIRS=("S-K","S-J","K-J")


def six(first,second):
    for r in linked(first,second):
        yield r.group,r.request,r.width,r.weight,(r.b,r.mq,None,r.mp,r.cp,None,r.cq,r.o)


def full(rows):
    """Reuse all P/Q checks on the shared grades. Read 010 and 101 separately."""
    rows=list(rows)
    if any(len(r)!=len(FULL) for r in rows):raise ValueError("wrong number of columns")
    def project(name):
        return [tuple(r[:3])+tuple(r[3+i] for i in COLUMNS[name]) for r in rows]
    basic=six(project("P"),project("Q"))
    for k,((g,uid,w,z,y),data) in enumerate(zip(basic,rows,strict=True),1):
        assert uid==data[1]
        out=list(y)
        for j in (2,5):out[j]=checked_grade(data[3+j],k)
        yield g,uid,w,z,tuple(out)


def full_file(f):
    reader=csv.reader(f,strict=True)
    header=next(reader,[])
    if sorted(header)!=sorted(FULL):raise ValueError("expected exactly "+",".join(FULL))
    ids=[header.index(k) for k in FULL]
    rows=[]
    for row in reader:
        if len(row)!=len(header):raise ValueError(f"wrong number of fields on line {reader.line_num}")
        rows.append(tuple(row[i] for i in ids))
    return full(rows)


def contrast(values,eligible):
    """Compare each pair in the two contexts of its remaining factor."""
    complete=values[2] is not None
    pairs={}
    for tag in PAIRS if complete else PAIRS[:1]:
        a,b=BIT[tag[0]],BIT[tag[2]]
        early=values[a]-values[b]
        late=values[7^b]-values[7^a]
        lo,hi=sorted((early,late))
        pairs[tag]=dict(alone=early,removal=late,uniform=(early+late)/2,low=lo,high=hi,
                        strict=None if not eligible else (tag[0] if lo>0 else tag[2] if hi<0 else None))
    summary=dict(eligible=eligible,contrasts=pairs)
    if complete:
        # Average the increments of each switch over all six permutations.
        v={}
        for tag,bit in BIT.items():
            others=[i for i in (1,2,4) if bit!=i]
            v[tag]=((values[bit]-values[0]+values[7]-values[7^bit])/3
                    +sum(values[k|bit]-values[k] for k in others)/6)
        assert sum(v.values())==values[7]-values[0]
        assert all(v[k[0]]-v[k[2]]==t["uniform"] for k,t in pairs.items())
        summary["uniform_marginals"]=v
    return summary


def evaluate(rows):
    """Measure in percentage points over every group, including groups without gains."""
    rows=list(rows)
    if not rows:raise ValueError("empty grid")
    sizes=Counter(r[0] for r in rows)
    assert sum(r[3] for r in rows)==100
    complete=rows[0][-1][2] is not None
    total=[F(0) if x is not None else None for x in rows[0][-1]]
    on_gain=total.copy()
    for g,uid,w,z,y in rows:
        b,o=y[0],y[7]
        for i,score in enumerate(y):
            if score is not None:
                total[i]+=z*score
                on_gain[i]+=z*max(F(0),min(score,o)-b)
    assert on_gain[0]==0
    return dict(groups=len(sizes),requests=len(rows),width=rows[0][2],complete=complete,
                units="percentage points over all groups",overall=contrast(total,F(100)),
                corrections=contrast(on_gain,on_gain[7]))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--paired",metavar="CSV",nargs=2,help="P and Q in that order")
    mode.add_argument("--full",metavar="CSV",help="all eight grades per request")
    parser.add_argument("--exact",action="store_true",help="emit fractions as strings")
    args=parser.parse_args()
    try:
        if args.full is None:
            data=six(*from_paths(args.paired))
        else:
            with open(args.full,encoding="utf-8-sig",newline="") as f:
                data=full_file(f)
        result=evaluate(data)
        print(json.dumps(result,default=lambda x:convert(x,args.exact),allow_nan=False,indent=2))
    except (OSError,ValueError,OverflowError,csv.Error) as err:
        parser.error(str(err))
