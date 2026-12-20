"""Audit a proposed replacement on exactly the same questions as B and O.

One row per reference record. All scores lie in [0,1]. This command gives
descriptive point estimates only. See the analysis modules for joint tests.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction as F
import gzip
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent/"data"
FIELDS = ("score","kept","other","lost")
PLAN = ((4,8,14,7,15,6,5,16),(4,0,12,1,11,2,3,10))
NAMES = ("B","O","001","Keep","101","X","Z","Hard")


def classify(b,o,a):
    """Credit is the length of the part of (b,o] that the alternative preserves."""
    kept = max(F(),min(a,o)-b)
    other = max(F(),a-max(b,o))
    lost = max(F(),b-a)
    assert min(kept,other,lost)>=0 and kept<=max(F(),o-b)
    assert a == b+kept+other-lost
    return (a,kept,other,lost)


def validate(names,rows):
    if (names[:2]!=("B","O") or len(names)<3 or len(set(names))!=len(names)
            or any(k in ("group","request") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",k) for k in names)):
        raise ValueError("use group,request,B,O followed by distinct policy names")
    keys = set()
    for g,q,z in rows:
        if any(not k or k.strip()!=k for k in (g,q)) or (g,q) in keys:
            raise ValueError("each group and request pair must be unique and nonempty")
        if len(z)!=len(names) or not all(isinstance(v,F) and 0<=v<=1 for v in z):
            raise ValueError("one grade in [0,1] per policy")
        keys.add((g,q))
    if not keys:
        raise ValueError("no records")


def summarize(names,rows,weight):
    validate(names,rows)
    if weight not in ("rows","groups"):
        raise ValueError("weight")
    sizes = Counter(g for g,_,_ in rows)
    totals = {k:[F() for _ in FIELDS] for k in names}
    denom = len(rows) if weight=="rows" else len(sizes)
    for g,_,z in rows:
        w = F(100,denom*(1 if weight=="rows" else sizes[g]))
        for k,a in zip(names,z,strict=True):
            for j,value in enumerate(classify(z[0],z[1],a)):
                totals[k][j] += w*value
    assert all(p==totals["B"][0]+u+v-l for p,u,v,l in totals.values())
    return dict(records=len(rows),groups=len(sizes),weight=weight,scale=100,
                policies={k:dict(zip(FIELDS,v,strict=True)) for k,v in totals.items()})


def custom(stream):
    reader = csv.reader(stream,strict=True)
    head = tuple(next(reader,()))
    if head[:4]!=("group","request","B","O"):
        raise ValueError("expected group,request,B,O followed by policy names")
    items = []
    for n,line in enumerate(reader,2):
        if len(line)!=len(head):
            raise ValueError(f"wrong number of fields on row {n}")
        try:
            items.append((line[0],line[1],tuple(F(x) for x in line[2:])))
        except (ValueError,ZeroDivisionError) as e:
            raise ValueError(f"invalid grade on row {n}") from e
    validate(head[2:],items)
    return head[2:],items


def pages(reader,exact=False,root=ROOT):
    from analysis.preview import replay
    key = {"7B":"hpeval7","Smol":"hpevals"}[reader]
    slots = replay(root/"preview.json.gz")
    data = json.loads(gzip.decompress((root/"hard_page"/(key+".json.gz")).read_bytes()))
    assert data["name"]==key and data["groups"]==173 and len(data["examples"])==834
    rows = []
    for r,s in zip(data["examples"],slots,strict=True):
        assert s==r["slot"]
        grades = r["exact" if exact else "score"]
        assert len(grades)==18 and grades[:9:4]==grades[9::4]
        z = tuple(F(grades[j]).limit_denominator(100000) for j in PLAN[s])
        assert all(abs(float(v)-grades[j])<=2e-13 for v,j in zip(z,PLAN[s],strict=True))
        rows.append((str(r["group"]),str(r["display"])+"-"+str(r["iteration"]),z))
    assert len(set(g for g,_,_ in rows))==173
    return NAMES,rows


def photos(panel,root=ROOT):
    from factor_choices import isolated
    from analysis.hard_photo import read
    if panel=="split":
        from analysis.split_weights import read as split_read
        data = split_read(root)
        names = ("B","O","Mask","Keep","101","X","Boost","Hard")
    elif panel in ("hard","matched","aligned"):
        data = read(root,earlier=panel!="hard")
        names = NAMES if panel=="hard" else NAMES[:-1]+("100",)
    else:
        raise ValueError("panel")
    assert [r["preview"] for r in data[::2]]==[r["preview"] for r in data[1::2]]
    slots = isolated([r["preview"] for r in data[::2]])
    assert slots==[r["slot"] for r in data]
    if panel=="aligned":
        obs = json.loads((root/"visibility/observations.json").read_bytes())
        assert obs["order"]=="designated positive then partner"
    out = []
    for r,s in zip(data[1088:],slots[1088:],strict=True):
        g,d,h = (r[k] for k in ("group","display","iteration"))
        tag,first = ("single",136) if g<293 else ("two",293) if g<519 else ("U",519)
        assert first<=g<693 and d in (0,1)
        if panel=="aligned":
            owner,codes = obs["panels"][tag][g-first][h//2]
            assert owner^d^(h%2)==r["annotated"]
            if codes!=["YN","YN"]:
                continue
        grades = r["primary"]["score"]
        assert len(grades)==18 and grades[:9:4]==grades[9::4] and set(grades)<={0,1}
        out.append((str(g),str(d)+"-"+str(h),tuple(F(grades[j]) for j in PLAN[s])))
    assert len(out)==(2364 if panel=="aligned" else 3132)
    return names,out


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--photos",choices=("matched","aligned","hard","split"))
    data.add_argument("--pages",choices=("7B","Smol"))
    data.add_argument("--csv",type=Path)
    p.add_argument("--weight",choices=("rows","groups"))
    p.add_argument("--exact",action="store_true",help="use exact match for pages")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--json",action="store_true",help="exact fractions of 100 points")
    mode.add_argument("--export",action="store_true",help="emit anonymous grades from the bundled experiment")
    args = p.parse_args()
    if args.exact and not args.pages:
        p.error("--exact applies to pages")
    if args.csv:
        if args.export or not args.weight:
            p.error("custom grades require --weight and cannot be re-exported")
        with args.csv.open("r",encoding="utf-8",newline="") as f:
            names,rows = custom(f)
        weight = args.weight
    else:
        if args.weight:
            p.error("bundled weights are fixed")
        if args.photos:
            names,rows = photos(args.photos)
            weight = "rows"
        else:
            names,rows = pages(args.pages,args.exact)
            weight = "groups"
    result = summarize(names,rows,weight)
    if args.export:
        output = csv.writer(sys.stdout,lineterminator="\n")
        output.writerow(("group","request",*names))
        output.writerows((g,i,*z) for g,i,z in rows)
    elif args.json:
        print(json.dumps(result,default=str,indent=2))
    else:
        counts = bool(args.photos)
        unit = "request counts" if counts else "points out of 100"
        print(f"{len(rows)} records in {result['groups']} groups, equal {weight}, {unit}")
        width = max(8,*map(len,names))
        print("policy".ljust(width),*(k.rjust(9) for k in FIELDS))
        for name,r in result["policies"].items():
            values = list(r.values())
            if counts:
                values = [v*len(rows)/100 for v in values]
                assert all(x.denominator==1 for x in values)
            print(name.ljust(width),*(f"{int(t):9d}" if counts else f"{float(t):9.3f}" for t in values))


if __name__=="__main__":
    main()
