"""Compare reallocation at two matched suffix sums, using paired outcomes.

Use --export for an anonymous, row-linked CSV including active flags.
For exact empirical bands and sensitivity bounds use analysis.matched_s.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

LABELS=("000","001","Keep","100","101","X","111","Z")
COHORTS=("familiar","single","two","U")
HEADER=("panel","pair","display","request","prediction",*LABELS,*("flag_"+k for k in LABELS))
PLAN=((4,14,7,16,15,6,8,5),(4,12,1,10,11,2,0,3))


def measured(root):
    from factor_choices import isolated
    doc=json.loads(gzip.decompress((root/"matched_s/mseval7.json.gz").read_bytes()))
    examples=doc["examples"]
    assert (doc["name"],doc["exchange"],doc["blocks"],len(examples))==("mseval7","dev",693,4220)
    signals=[r["preview"] for r in examples[::2]]
    assert signals==[r["preview"] for r in examples[1::2]]
    predicted=isolated(signals)
    assert predicted==[r["slot"] for r in examples]
    data=[]
    n=0
    for group in range(693):
        tag=COHORTS[int(group>=136)+int(group>=293)+int(group>=519)]
        for display in (0,1):
            for i in range(4 if tag in ("familiar","two") else 2):
                r=examples[n]
                assert (r["group"],r["display"],r["iteration"])==(group,display,i)
                slot=predicted[n]
                a=r["primary"]
                for c in a.values():
                    assert len(c)==18 and c[0:9:4]==c[9::4]
                scores=[a["score"][j] for j in PLAN[slot]]
                flags=[int(a["cap"][j] or a["tie"][j]) for j in PLAN[slot]]
                assert set(scores+flags)<={0,1}
                data.append((tag,group,display,i,slot,*scores,*flags))
                n+=1
    assert n==len(examples)
    return data


def summary(data):
    """Only needs eight binary scores, in LABELS order."""
    assert data and all(len(r)==8 and set(r)<={0,1} for r in data)
    out={}
    for j,label in enumerate(LABELS):
        kept=sum(r[j] for r in data if not r[0] and r[6])
        other=sum(r[j] for r in data if not r[0] and not r[6])
        lost=sum(1-r[j] for r in data if r[0])
        hits=sum(r[j] for r in data)
        assert hits==sum(r[0] for r in data)+kept+other-lost
        out[label]=[hits,kept,other,kept+other,lost]
    for name,left,right in (("sites252","101","001"),("sites288","X","Keep"),
                            ("change","sites288","sites252"),("suffix","X","101")):
        out[name]=[a-b for a,b in zip(out[left],out[right],strict=True)]
    return out


def main():
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel",choices=("evaluation","pool")+COHORTS,default="evaluation")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--export",action="store_true",help="write one CSV row for each request in the selected panel")
    mode.add_argument("--json",action="store_true",help="write the descriptive totals as JSON")
    args=p.parse_args()
    names=(COHORTS if args.panel=="pool" else COHORTS[1:] if args.panel=="evaluation" else (args.panel,))
    rows=[r for r in measured(Path(__file__).resolve().parent/"data") if r[0] in names]
    if args.export:
        w=csv.writer(sys.stdout,lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(rows)
        return
    result=summary([r[5:13] for r in rows])
    groups=len({r[1] for r in rows})
    columns=["hits","kept","else","fixed","lost"]
    if args.json:
        print(json.dumps(dict(pairs=groups,requests=len(rows),columns=columns,rows=result),indent=2))
        return
    print(f"{args.panel}   {groups} pairs   {len(rows)} requests")
    print(f"{'Reading':<12}"+''.join(f"{k:>8}" for k in columns))
    for i,(k,t) in enumerate(result.items()):
        if i==len(LABELS):print()
        print(f"{k:<12}"+''.join(f"{v:>8d}" if i<len(LABELS) else f"{v:>+8d}" for v in t))
    print("sites252 = 101 minus 001.  sites288 = X minus Keep.")
    print("change = sites288 minus sites252.  suffix = X minus 101.")
    print("Lost counts discarded baseline successes. All contrasts are paired counts.")


if __name__=="__main__":main()
