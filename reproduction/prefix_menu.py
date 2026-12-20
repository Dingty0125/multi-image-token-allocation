"""Compare a menu of suffix weights on paired binary grades.

Run without arguments on the measured requests. Pass --export to write CSV.
Passing a CSV path uses only that file. No model or network is required.
"""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

MASS=(0,9,18,36,72,144,216,252,270,279,288)
HEADER=("stage","group","request","polarity","O","reallocated",*("s"+str(m) for m in MASS))


def measured(root):
    from factor_choices import isolated
    doc=json.loads(gzip.decompress((root/"mass11/sweval7.json.gz").read_bytes()))
    rows=doc["examples"]
    assert (doc["name"],doc["panel"],doc["blocks"],doc["exchange"],len(rows))==("sweval7","menu",693,"dev",4220)
    # This subprocess sees only pairs of stored scores. Each pair
    # supplies the two decisions for presence and absence.
    signals=[a["preview"] for a in rows[::2]]
    assert len(signals)==2110 and signals==[z["preview"] for z in rows[1::2]]
    slots=isolated(signals)
    assert slots==[r["slot"] for r in rows]
    sequence=[(p,d,j) for p in range(693) for d in range(2)
              for j in range(4 if p<136 or 293<=p<519 else 2)]
    assert sequence==[(x["group"],x["display"],x["iteration"]) for x in rows]
    # All equal-count menus are read in physical coordinates.
    left={0:1,9:2,18:10,36:12,72:3,144:4,216:5,252:14,270:16,279:6,288:7}
    table=[]
    for i,(s,r) in enumerate(zip(slots,rows,strict=True)):
        a=r["primary"]["score"]
        assert len(a)==18 and a[:9:4]==a[9::4]
        z=[a[left[288-m if s else m]] for m in MASS]
        tag="calibrate" if r["group"]<136 else "evaluate"
        table.append((tag,str(r["group"]),str(i),("with","without")[i%2],a[0 if s else 8],a[11 if s else 15],*z))
    meta=dict(previews=len(signals),checked=len(slots),ties=2*sum(x==y for x,y in signals),
              misses=sum(m!=r["annotated"] for m,r in zip(slots,rows,strict=True)),
              slots_sha256=sha256(bytes(slots)).hexdigest())
    return table,meta


def read(stream):
    rows=csv.reader(stream,strict=True)
    if tuple(next(rows,()))!=HEADER:raise ValueError("expected "+",".join(HEADER))
    table=[]
    for i,r in enumerate(rows,2):
        if len(r)!=len(HEADER) or any(t not in ("0","1") for t in r[4:]):
            raise ValueError(f"expected 13 binary grades on row {i}")
        table.append((*r[:4],*map(int,r[4:])))
    return table


def check(rows):
    used=set()
    groups={}
    for i,r in enumerate(rows,2):
        if len(r)!=len(HEADER):raise ValueError("unexpected width")
        stage,group,request,polarity,*scores=r
        if not all(type(s) is str and s and s==s.strip() for s in r[:4]):
            raise ValueError(f"invalid identifier on row {i}")
        if stage not in ("calibrate","evaluate") or polarity not in ("with","without"):
            raise ValueError(f"bad split or polarity on row {i}")
        if any(type(n) is not int or n not in (0,1) for n in scores):
            raise ValueError(f"expected binary grades on row {i}")
        if request in used:raise ValueError(f"duplicate request on row {i}")
        used.add(request)
        if groups.setdefault(group,stage)!=stage:raise ValueError("group crosses the split")
    if set(groups.values())!={"calibrate","evaluate"}:raise ValueError("need both stages")


def gain(r):
    return int(r[4]>r[6+MASS.index(144)])


def calibrate(rows):
    """Rank on the calibration part only. Give each request equal weight."""
    if any(r[0]!="calibrate" for r in rows):raise ValueError("calibration only")
    def select(p=None,total=False):
        subset=[r for r in rows if p is None or r[3]==p]
        if not subset:raise ValueError("both clause polarities are needed for calibration")
        def cost(mass):
            j=6+MASS.index(mass)
            hits=sum(r[j] for r in subset)
            kept=sum(r[j]*gain(r) for r in subset)
            order=(hits,kept) if total else (kept,hits)
            return -order[0],-order[1],abs(mass-144),mass
        return min(MASS,key=cost)
    return dict(keep=select(),total=select(total=True),with_cue=select("with"),without_cue=select("without"))


def report(rows):
    check(rows)
    train=[r for r in rows if r[0]=="calibrate"]
    choices=calibrate(train)
    def summarize(part):
        g=[gain(r) for r in part]
        runs={str(m):[r[j+6] for r in part] for j,m in enumerate(MASS)}
        runs["101"]=[r[5] for r in part]
        runs["111"]=[r[4] for r in part]
        runs["maximum"]=[max(r[6:]) for r in part]
        for key in ("keep","total"):runs[key]=runs[str(choices[key])]
        runs["polarity"]=[r[6+MASS.index(choices[r[3]+"_cue"])] for r in part]
        out={}
        for key,col in runs.items():
            triples=list(zip(col,g,runs["252"],strict=True))
            kept=sum(v*a for v,a,_ in triples)
            out[key]=dict(hits=sum(col),kept=kept,miss=sum(g)-kept,
                          rescued=sum(v*a*(1-b) for v,a,b in triples),
                          forfeit=sum((1-v)*a*b for v,a,b in triples))
            assert kept==sum(a*b for _,a,b in triples)+out[key]["rescued"]-out[key]["forfeit"]
        return dict(requests=len(part),groups=len({r[1] for r in part}),gains=sum(g),scores=out)
    return dict(selected=choices,calibration=summarize(train),
                evaluation=summarize([r for r in rows if r[0]=="evaluate"]),pool=summarize(rows))


def main():
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",nargs="?",type=Path,help="use a separate table of grades")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--export",action="store_true",help="write the measured grades to standard output")
    mode.add_argument("--json",action="store_true",help="report every setting and both stages")
    a=parser.parse_args()
    if a.csv:
        if a.export:parser.error("export takes no input file")
        with a.csv.open(newline="",encoding="utf-8") as f:data=read(f)
        info=None
    else:data,info=measured(Path(__file__).resolve().parent/"data")
    if a.export:
        check(data)
        handle=csv.writer(sys.stdout,lineterminator="\n")
        handle.writerow(HEADER)
        handle.writerows(data)
        return
    z=report(data)
    if info is not None:z["selection_check"]=info
    if a.json:
        print(json.dumps(z,indent=2))
        return
    d=z["evaluation"]
    print("Chosen on the calibration groups",z["selected"])
    print("Evaluation",d["groups"],"groups,",d["requests"],"requests,",d["gains"],"O corrections")
    print("Reading        Hits   Kept   Miss   Saved   Dropped")
    for k in ("111","101","252","keep","total","polarity","maximum"):
        x=d["scores"][k]
        legend={"252":"001","maximum":"Any*","polarity":"Clause"}.get(k,k)
        print(f"{legend:<12} {x['hits']:6} {x['kept']:6} {x['miss']:6} {x['rescued']:7} {x['forfeit']:9}")
    print("Saved and dropped compare with 001 on original corrections.")
    print("* Any uses the answer to choose among the eleven responses.")


if __name__=="__main__":main()
