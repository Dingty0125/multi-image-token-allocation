"""Compare two sets of controls at one budget, holding both endpoint grades fixed."""
from collections import Counter
import argparse
import csv
from fractions import Fraction
import gzip
import json
from pathlib import Path
import sys

from recovery_audit import HEADER, ISOLATED, match, read_csv

DATA = Path(__file__).resolve().parent / "data"


def compare(first, second):
    tables=[]
    widths=[]
    for values in (first,second):
        rows=list(values)
        keys,groups,_=match(rows)
        if len(keys)!=1:
            raise ValueError("supply exactly one width in each file")
        widths.append(keys[0])
        tables.append({r[1]:(r[0],tuple(Fraction(str(t)) for t in r[3:])) for r in rows})
    a,b=tables
    if widths[0]!=widths[1] or a.keys()!=b.keys():
        raise ValueError("the width and request identifiers must agree")
    size=Counter(g for g,v in a.values())
    weights=Counter()
    counts=Counter()
    binary=True
    signed=(0,-1,1,0)
    levels=[Fraction(),Fraction()]
    for uid,(g,x) in a.items():
        other,y=b[uid]
        if g!=other:
            raise ValueError("sampling group changed")
        if any(v<0 or v>1 for v in (*x,*y)):
            raise ValueError("grades must be in [0,1]")
        if x[::3]!=y[::3]:
            raise ValueError("B or O changed. Check both readings before comparing fixed gains.")
        binary=binary and all(v in (0,1) for v in (*x,*y))
        weight=Fraction(1,len(size)*size[g])
        start,end=x[0],x[3]
        if start>=end:
            continue
        ticks=sorted({start,end,*(t for t in (*x,*y) if start<t<end)})
        for lo,hi in zip(ticks,ticks[1:]):
            pair=tuple(2*int(m>=hi)+int(c>=hi) for base,m,c,joint in (x,y))
            weights[pair]+=weight*(hi-lo)
            counts[pair]+=1
        for i,(_,m,c,_) in enumerate((x,y)):
            levels[i]+=weight*(min(end,max(m,start))-min(end,max(c,start)))
    assert len(size)==groups
    changed=sum(v for (i,j),v in weights.items() if i!=j)
    direct=2*(weights[1,2]-weights[2,1])
    net=sum((signed[j]-signed[i])*v for (i,j),v in weights.items())
    assert net==levels[1]-levels[0]
    def matrix(c,dtype):
        return [[dtype(c[i,j]) for j in range(4)] for i in range(4)]
    result=dict(width=widths[0],requests=len(a),groups=groups,binary=binary,order=list(ISOLATED),
                gain=float(sum(weights.values())),weighted=matrix(weights,float),
                H_first=float(levels[0]),H_second=float(levels[1]),change=float(net),
                changed=float(changed),direct_contribution=float(direct),other_contribution=float(net-direct))
    if binary:
        result['counts']=matrix(counts,int)
    return result


def example():
    # 7B's own preview. No reference side enters the four indices.
    d=json.loads(gzip.decompress((DATA/"grids"/"mheval7.json.gz").read_bytes()))
    assert d["name"]=="mheval7" and d["groups"]==136
    p,q=[],[]
    for x in d["examples"]:
        a=x["slot"]
        assert a in (0,1)
        # The stored grid uses left count first, then assigned left weight.
        indices=[4,4+(1-2*a),4+3*(1-2*a),4+4*(1-2*a)]
        group=str(x["group"])
        uid="-".join(str(x[t]) for t in ("group","display","iteration"))
        for dest,col in ((p,"whole_prefix"),(q,"score")):
            dest.append((group,uid,288,*(x[col][j] for j in indices)))
    return p,q


def photos(panel, exchange=False, root=DATA):
    """Use only preview differences to orient each full, same-execution grade grid."""
    key={"familiar":"fmseen7","single":"fmnew7"}[panel]
    doc=json.loads(gzip.decompress((root/"photo_match"/(key+".json.gz")).read_bytes()))
    assert doc["panel"]==panel and doc["name"]==key and doc["exchange"]=="all"
    branch="exchange" if exchange else "primary"
    p,q=[],[]
    for row in doc["examples"]:
        a,b=row["preview"]
        second=int((b<a) if row["iteration"]%2 else (b>a))
        assert second==row["slot"]
        # Indices are row-major in (retained sites, assigned sum) for the left image.
        high=0 if second else 2
        indices=(4,3+high,3*high+1,4*high)
        values=row[branch]["score"]
        assert len(values)==18 and values[:9:4]==values[9::4]
        group=str(row["group"])
        uid="-".join([panel,branch,group,str(row["display"]),str(row["iteration"])])
        for target,off in ((p,0),(q,9)):
            target.append((group,uid,288,*(values[i+off] for i in indices)))
    assert len(p)==len(q)==(1088 if panel=="familiar" else 628)
    return p,q


def pages(reader, exact=False, root=DATA):
    """One grade per reference record, preserving shared outputs and component sizes."""
    name={"7B":"poeval7","Smol":"poevals"}[reader]
    grid=json.loads(gzip.decompress((root/"page_onset"/(name+".json.gz")).read_bytes()))
    scores=json.loads(gzip.decompress((root/"preview.json.gz").read_bytes()))
    assert grid["name"]==name and len(scores)==len(grid["examples"])==834
    p,q=[],[]
    for i,(x,(left,right)) in enumerate(zip(grid["examples"],scores,strict=True)):
        # Independent fixed-score replay. Only the question scores choose the sign.
        slot=int(right>left)
        if slot!=x["slot"]:raise ValueError("stored preview disagrees with scores")
        values=x["exact" if exact else "score"]
        assert len(values)==18
        for dest,origin in ((p,4),(q,13)):
            columns=[origin+j*(1-2*slot) for j in (0,1,3,4)]
            dest.append((str(x["group"]),str(i+1),384,*(values[t] for t in columns)))
    return p,q


def photo_bounds(matrix):
    """Witness sharpness for the pooled 7B photo example in Appendix M."""
    possible=(
        ((0,0,16,0),(14,20,4,35),(0,0,11,0),(0,0,34,0)),
        ((7,0,9,0),(7,20,17,29),(0,0,11,0),(0,0,28,6)),
        ((10,5,0,1),(0,8,65,0),(3,0,0,8),(1,7,0,26)),
    )
    def release(t):
        assert len(t)==4 and all(len(row)==4 for row in t)
        assert all(type(v) is int and v>=0 for row in t for v in row)
        rows=tuple(map(sum,t))
        cols=tuple(map(sum,zip(*t)))
        moved=sum(rows)-sum(t[i][i] for i in range(4))
        value=t[1][2]-t[2][1]
        return rows,cols,moved,value
    p,q,w,actual=release(matrix)
    assert p==(16,73,11,34) and q==(14,20,65,35) and w==90
    change=(q[2]-q[1])-(p[2]-p[1])
    lo=p[1]+q[2]-sum(p)
    hi=min(p[1],q[2])
    stronger=max(lo,change-w)
    assert lo<=stronger<=actual<=hi
    for i,(t,target) in enumerate(zip(possible,(lo,stronger,hi),strict=True)):
        a,b,u,v=release(t)
        assert (a,b)==(p,q) and v==target
        if i:assert u==w
    return lo,stronger,actual,hi


def main():
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("files",type=Path,nargs="*",help="two matching grade CSVs, first and second")
    p.add_argument("--export",choices=("P","Q"),help="export one start from an included example")
    cases=p.add_mutually_exclusive_group()
    cases.add_argument("--pages",choices=("7B","Smol"),help="use the original document questions")
    cases.add_argument("--photos",choices=("familiar","single"),help="use the same-batch photo studies")
    p.add_argument("--exchange",action="store_true",help="use the opposite batch layout with --photos")
    p.add_argument("--exact",action="store_true",help="use exact match with --pages")
    args=p.parse_args()
    if args.exact and not args.pages:p.error("--exact requires --pages")
    if args.exchange and not args.photos:p.error("--exchange requires --photos")
    if (args.pages or args.photos) and args.files:p.error("a stored example takes no files")
    if not args.files:
        if args.pages:first,second=pages(args.pages,args.exact)
        elif args.photos:first,second=photos(args.photos,args.exchange)
        else:first,second=example()
        if args.export:
            writer=csv.writer(sys.stdout,lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows(first if args.export=="P" else second)
            return
        result=compare(first,second)
        if args.photos:
            assert result["requests"]==(1088 if args.photos=="familiar" else 628)
            print(json.dumps(result,allow_nan=False,indent=2))
            return
        if args.pages:
            assert result["requests"]==834 and result["groups"]==173
            print(json.dumps(result,allow_nan=False,indent=2))
            return
        assert result["requests"]==1088 and result["groups"]==136
        print("7B photos at 288 sites. Rows start weighting at the first visible visual key.")
        print("Columns start at the question. Only gains are counted.")
        print("            "+"".join(f"{k:>10}" for k in ISOLATED))
        for k,row in zip(ISOLATED,result["counts"],strict=True):
            print(f"{k:>12}"+"".join(f"{v:10d}" for v in row))
        for name,items in (("Visual prefix",result["counts"]),("Question",zip(*result["counts"]))):
            zero,c,m,both=map(sum,items)
            print(name,"M",m+both,"C",c+both)
        n=result["requests"]
        print("Gains",sum(map(sum,result["counts"])),"Moved",round(n*result["changed"]))
        print("M minus C on gains",round(n*result["H_first"]),"to",round(n*result["H_second"]))
        print("Change",round(n*result["change"]),"from exclusive switches",
              round(n*result["direct_contribution"]),"and other moves",round(n*result["other_contribution"]))
        a,b,observed,upper=photo_bounds(result["counts"])
        print("Net forward switches. Pooled histograms",a,"to",upper,
              "with movement",b,"to",upper,"observed",observed)
    elif len(args.files)==2 and not args.export:
        try:
            with args.files[0].open(encoding="utf-8-sig",newline="") as a, \
                 args.files[1].open(encoding="utf-8-sig",newline="") as b:
                result=compare(read_csv(a),read_csv(b))
        except (OSError,csv.Error,ValueError,ZeroDivisionError) as exc:
            p.error(str(exc))
        print(json.dumps(result,allow_nan=False,indent=2))
    else:
        p.error("use no files for the example or two grade files to compare")


if __name__=="__main__":
    main()
