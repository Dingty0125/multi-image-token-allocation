"""Compare all eight readings at any value for retaining an ordinary correction.

One count unit per request, also for a CSV with unequal group sizes.
"""
import argparse
import csv
from fractions import Fraction as F
import json
from pathlib import Path
import sys
from analysis.eight_choices import ARMS, SUBSETS, TAGS, inputs, leaders, sample
from analysis.eight_policy import safe, sum_lines
from factor_example import FULL
from switch_effects import full_file


def bundled(panel):
    data=inputs()
    for tag in SUBSETS.get(panel,(panel,)):
        for i,(g,_,grades,marks) in enumerate(sample(data[tag],tag,136 if tag=="single" else 0)):
            yield (f"{tag}-{g}",f"{tag}-q{i}",288), grades,marks


def compare(records,value):
    """Use the common grade-threshold convention for partial credit."""
    a=F(value)
    if a<1:raise ValueError("value must be at least one")
    totals=[[0]*5 for _ in ARMS]
    observations=0
    marked=[]
    n_gain=0
    for grades,flags in records:
        if flags is not None:
            marked.append((grades,flags))
        observations+=1
        b,o=grades[0],grades[7]
        gain=max(o-b,0)
        n_gain+=gain
        for j,x in enumerate(grades):
            keep=max(min(o,x)-b,0)
            add=max(x-o,0)
            miss=gain-keep
            other=max(min(b,o)-x,0)
            assert x==o+add-miss-other
            for k,y in enumerate((x,keep,add,miss,other)):
                totals[j][k]+=y
    if not observations:raise ValueError("empty panel")
    labels=("all","kept","add","miss","other")
    table={}
    lines={}
    for arm,row in zip(ARMS,totals,strict=True):
        lines[arm]=tuple(row[:2])
        table[arm]=dict(zip(labels,row,strict=True),score=row[0]+(a-1)*row[1])
    v=max(row["score"] for row in table.values())
    winners=[arm for arm,row in table.items() if row["score"]==v]
    answer=dict(value=a,requests=observations,ordinary_gains=n_gain,settings=table,
                highest=winners,intervals=leaders(lines))
    if marked:
        if len(marked)!=observations:raise ValueError("incomplete marks")
        result=safe(sum_lines(marked))
        answer["under_all_regradings"]=[u for u,(lo,hi) in result.items()
                                         if F(lo)<=a and (hi is None or a<=F(hi))]
        answer["marked_intervals"]=result
    return answer


def render(result):
    """Print the same exact scores as the JSON output, preserving ties."""
    rows=[("Bits","All","Kept","Add","Miss","Other","Score","vs 111")]
    base=result["settings"]["111"]["score"]
    for name,x in sorted(result["settings"].items(), key=lambda it:(-it[1]["score"],it[0])):
        vals=[str(x[k]) for k in ("all","kept","add","miss","other","score")]
        d=x["score"]-base
        rows.append((name,*vals,("+" if d>0 else "")+str(d)))
    widths=[max(map(len,col)) for col in zip(*rows,strict=True)]
    text=[f"{result['requests']} requests | {result['ordinary_gains']} corrections (000 to 111) | "
          f"credit per retained correction = {result['value']}",
          "Bits give sites, prefix totals, suffix totals. 0 = equal, 1 = 7 to 1.",
          "Add, Miss and Other compare to 111. Miss counts lost corrections.",""]
    text.extend("  ".join(x.rjust(n) for x,n in zip(row,widths,strict=True)) for row in rows)
    text.extend(["","Leaders at this value   "+", ".join(result["highest"])])
    if "under_all_regradings" in result:
        text.append("Leaders under every allowed regrading   "+
                    (", ".join(result["under_all_regradings"]) or "none"))
    for field,heading in (("intervals","Recorded grades"),("marked_intervals","Every allowed regrading")):
        if field not in result:continue
        labels=[]
        for arm,(lo,hi) in sorted(result[field].items(),key=lambda e:(F(e[1][0]),e[0])):
            span=f"[{lo}, {hi}]" if hi is not None else f"[{lo}, infinity)"
            labels.append(arm+" "+span)
        text.append(heading+" (ties included)   "+("   ".join(labels) or "none"))
    return "\n".join(text)


def main():
    if not __debug__:raise RuntimeError("keep assertions enabled")
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--csv",type=Path,help="full eight-grade CSV, fixed grades only")
    group.add_argument("--panel",choices=(*TAGS,*SUBSETS),default="all")
    p.add_argument("--value",type=F,default=F(1),help="rational >=1, e.g. 3 or 7/4")
    output=p.add_mutually_exclusive_group()
    output.add_argument("--export",action="store_true",help="write bundled grades without flags as CSV")
    output.add_argument("--table",action="store_true",help="show exact scores and winning intervals as text")
    a=p.parse_args()
    if a.value<1:p.error("value must be at least 1")
    if a.export:
        if a.csv is not None or a.value!=1:p.error("use --export with a bundled panel only and no value")
        w=csv.writer(sys.stdout,lineterminator="\n")
        w.writerow(FULL)
        w.writerows((*key,*r) for key,r,_ in bundled(a.panel))
        return
    if a.csv is not None:
        with a.csv.open(encoding="utf8",newline="") as f:
            result=compare(((r,None) for *_,r in full_file(f)),a.value)
    else:
        result=compare(((r,m) for _,r,m in bundled(a.panel)),a.value)
    print(render(result) if a.table else json.dumps(result,default=str,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
