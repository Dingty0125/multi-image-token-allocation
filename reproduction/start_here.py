"""Reconstruct Figure 1, the five rows of paired estimates and the two document lower bounds."""
from pathlib import Path
import argparse
import json

import movement_bounds as movement
import onset_example as onset
import photo_choices
import receipt_example as receipts


def count(rows):
    m=sum(r[4] for r in rows)
    c=sum(r[5] for r in rows)
    return [len(rows),m,c,m-c]


def gains(rows):
    return [r for r in rows if r[3]<r[6]]


def paired_photos(prefix,question):
    """Take M from the second input and C from the first, checking the common anchors."""
    paired=[]
    for p,q in zip(prefix,question,strict=True):
        if p[:4]!=q[:4] or p[6]!=q[6]:
            raise ValueError("both starts must share requests, widths and both anchors")
        paired.append((*p[:4],q[4],p[5],p[6]))
    return paired


def points(first,second):
    x=onset.compare(first,second)
    return [100*x[k] for k in ("gain","changed","H_first","H_second","change")]


def replacement():
    """Evaluate the chosen weight, keeping the calibration photos separate."""
    from analysis import mass11 as menu
    from analysis.baseline_errors import panel
    rows=list(menu.rows())
    selected,_=menu.choose([r for r in rows if r.tag=="familiar"])
    assert selected[0]==selected[1]==288
    block=panel([r for r in rows if r.tag!="familiar"],menu.MASS.index(selected[0]))
    order={"Gains":"gain","Both miss":"both_wrong","B right":"correct","All":"all"}
    out={}
    for label,key in order.items():
        delta=block["contrasts"]["keep"][key]
        out[label]=[block["n"][key],block["hits"]["keep"][key],block["hits"]["101"][key],
                    delta["net"],delta["low"],delta["high"]]
    assert all(out["All"][j]==sum(r[j] for k,r in out.items() if k!="All") for j in range(4))
    return out


def combined(first):
    """Use the matched records and check both older columns before adding X."""
    import matched_sites
    data=matched_sites.measured(Path(__file__).resolve().parent/"data")
    rows=[r[5:13] for r in data if r[0]!="familiar"]
    assert len(rows)==3132
    table=matched_sites.summary(rows)
    def column(name):
        hits,kept,elsewhere,errors,lost=table[name]
        assert errors==kept+elsewhere and hits==table["000"][0]-lost+errors
        return [kept,elsewhere,hits-errors,hits]
    for j,name in enumerate(("Keep","101"),1):
        assert column(name)==[v[j] for v in first.values()]
    return dict(zip(first,column("X"),strict=True))


def compute():
    side=photo_choices.validate(Path(__file__).resolve().parent/"data"/"photo_match")
    p,q=onset.photos("familiar")
    test=[r for r in receipts.rows("7") if r[2]==384]
    first={"Photos at P":count(gains(p)),"Photos at Q":count(gains(q)),
           "Photos QP":count(gains(paired_photos(p,q))),"Photos PQ":count(gains(paired_photos(q,p))),
           "Receipts all":count(test),"Receipt gains":count(gains(test))}
    joint={"Earlier":points(*onset.example()),"Familiar":points(p,q),
           "Single":points(*onset.photos("single"))}
    limits={}
    for tag in ("7B","Smol"):
        p,q=onset.pages(tag)
        pt=joint["Pages "+tag]=points(p,q)
        b=movement.bounds(movement.summarize(p,True),movement.summarize(q,True))
        limits[tag]=[float(b["pooled"]["four"][0]),float(b["grouped"]["two"][0]),pt[1],
                     float(b["grouped"]["two"][1])]
    earlier=replacement()
    return dict(choices=side,opening=first,panels=joint,bounds=limits,replacement=earlier,
                combined=combined(earlier))


def display(title,fields,values,decimals):
    print("\n"+title)
    print(f"{'Panel':<16}"+"".join(f"{key:>10}" for key in fields))
    for label,row in values.items():
        print(f"{label:<16}"+"".join(f"{x:>10.{decimals}f}" for x in row))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json",action="store_true")
    args=parser.parse_args()
    result=compute()
    if args.json:
        print(json.dumps(result,allow_nan=False))
    else:
        for key,name in (("fmseen7","Familiar"),("fmnew7","Single")):
            row=result["choices"][key]
            print(f"{name} photos. {row['checked']} choices verified, {row['misses']} preview errors kept.")
        display("Figure 1. Net is Keep minus 101. Low and High vary the marked grades. X combines both changes.",
                ["Cases","Keep","101","Net","Low","High","X"],
                {k:[*v,result["combined"][k]] for k,v in result["replacement"].items()},0)
        display("Correct answers. In QP and PQ, the first start applies to M and the second to C.",
                ["Cases","M","C","M-C"],result["opening"],0)
        display("Points over all requests or document groups. P starts in the prefix, Q at the question.",
                ["Gain","Moved","H(P)","H(Q)","Q-P"],result["panels"],2)
        display("Pages. Pooled four-state lower bound, grouped two-total bounds and linked movement.",
                ["Pooled L","Group L","Observed","Group U"],result["bounds"],2)
        print("\nFor simultaneous intervals, follow PHOTO_MATCH.md, PAGE_ONSET.md and ONSET.md.")
