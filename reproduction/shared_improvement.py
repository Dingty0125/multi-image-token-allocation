"""Recover the same improvements, compare net changes and audit a new policy.

Use the included panels with no arguments. A custom CSV begins with group
and request, followed by the three named grade columns and optional others.
The input scores must use the same scale and reference for each request.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction as F
import json
from pathlib import Path
import audit_replacements as audit

PANELS=("photos","7B","Smol","7B-exact","Smol-exact")
PAPER=("O","Hard","Z")
CUSTOM=("baseline","reference","candidate")


def select(names,rows,roles):
    if len(roles)!=3 or len(set(roles))!=3 or any(k not in names for k in roles):
        raise ValueError("specify distinct columns for the baseline, reference and candidate")
    idx=[names.index(k) for k in roles]
    return [(g,q,tuple(z[i] for i in idx)) for g,q,z in rows]


def table(stream,roles):
    reader=csv.reader(stream,strict=True)
    header=tuple(next(reader,()))
    if (header[:2]!=("group","request") or len(header)<5 or len(set(header))!=len(header)
            or any(not k or k.strip()!=k for k in header)):
        raise ValueError("expected group,request and distinct grade column names")
    rows=[]
    for j,line in enumerate(reader,2):
        if len(line)!=len(header):
            raise ValueError(f"wrong number of columns in row {j}")
        try:
            values=tuple(F(v) for v in line[2:])
            if any(v<0 or v>1 for v in values):raise ValueError
        except (ValueError,ZeroDivisionError) as e:
            raise ValueError(f"expected grades from zero to one in row {j}") from e
        rows.append((line[0],line[1],values))
    return select(header[2:],rows,roles)


def pairwise_bounds(total,base,reference,candidate,gain,other,lead):
    """Bounds on shared credit from seven weighted margins, never linked credit.

    At a uniform common threshold the columns split by the three pass bits.
    Hold each policy total and the positive differences h-b, z-b and h-z.
    Requiring the eight cell masses to be nonnegative gives the interval.
    """
    joint=reference-lead
    reverse=candidate-joint
    low=max(F(),gain-lead,other-reverse,gain+other+base-total)
    high=min(gain,other,joint,base-joint-lead-reverse+gain+other)
    if low>high:
        raise ValueError("incompatible pairwise totals")
    return low,high


def accumulate(margins,w,b,h,z):
    for i,v in enumerate((1,b,h,z,max(0,h-b),max(0,z-b),max(0,h-z))):
        margins[i]+=w*v


def margin_report(groups,shared):
    pooled=[sum(col) for col in zip(*groups.values(),strict=True)]
    lo,hi=pairwise_bounds(*pooled)
    limits=[pairwise_bounds(*q) for q in groups.values()]
    left=sum(q[0] for q in limits)
    right=sum(q[1] for q in limits)
    assert lo<=left<=shared<=right<=hi
    return dict(pooled=[str(lo),str(hi)],grouped=[str(left),str(right)],
                unresolved=sum(a<b for a,b in limits))


def report(rows,weight="rows",counts=False):
    """A generic baseline, reference and candidate. Grade arithmetic stays rational."""
    audit.validate(("B","O","A"),rows)
    if weight not in ("rows","groups"):
        raise ValueError("weight must be rows or groups")
    if counts and (weight!="rows" or any(v not in (0,1) for _,_,z in rows for v in z)):
        raise ValueError("counts require binary grades and equal record weights")
    sizes=Counter(g for g,_,_ in rows)
    totals={k:F() for k in ("base","reference","candidate","gain","kept","extra","ref_lost","cand_lost")}
    margins={g:[F() for _ in range(7)] for g in sizes}
    for g,_,(b,h,z) in rows:
        w=F(1) if counts else F(100,len(rows) if weight=="rows" else len(sizes)*sizes[g])
        accumulate(margins[g],w,b,h,z)
        _,r,extra,lost=audit.classify(b,h,z)
        gain=max(0,h-b)
        for k,x in zip(totals,(b,h,z,gain,r,extra,max(0,b-h),lost),strict=True):
            totals[k]+=w*x
    t=totals
    d=t["reference"]-t["base"]
    step=t["candidate"]-t["base"]
    assert d==t["gain"]-t["ref_lost"] and step==t["kept"]+t["extra"]-t["cand_lost"]
    assert 0<=t["kept"]<=t["gain"]
    u=t["kept"]+t["extra"]
    t.update(other_gain=u,volume_ratio=u/t["gain"] if t["gain"] else None,
             reverse_share=t["kept"]/u if u else None)
    t.update(missed=t["gain"]-t["kept"],credit=2*t["kept"]-t["gain"],
             ref_net=d,cand_net=step,share=t["kept"]/t["gain"] if t["gain"] else None,
             net_ratio=step/d if d>0 else None)
    return dict(records=len(rows),groups=len(sizes),weight=weight,unit="count" if counts else "points",
                bounds=margin_report(margins,t["kept"]),
                totals={k:None if v is None else str(v) for k,v in t.items()})


def restrict_photos(rows,cues):
    """Match the earlier cue inspections by pair, display and iteration.

    Use the earlier export only to identify rows. All three scores come
    from the Hard batch. Check the shared O and Z values across batches.
    """
    if cues not in ("supported","other"):
        raise ValueError("unknown cue subset")
    names,subset=audit.photos("aligned")
    audit.validate(names,subset)
    approved={(g,q):(v[names.index("O")],v[names.index("Z")]) for g,q,v in subset}
    assert len(approved)==2364 and len(rows)==3132
    found={(g,q):(b,z) for g,q,(b,h,z) in rows if (g,q) in approved}
    assert found==approved
    return [row for row in rows if (row[:2] in approved)==(cues=="supported")]


def bundled(panel,cues=None):
    if panel not in PANELS:raise ValueError("unknown panel")
    if panel=="photos":
        names,rows=audit.photos("hard")
    else:
        names,rows=audit.pages(panel.split("-")[0],panel.endswith("-exact"))
    counts=panel=="photos" or panel.endswith("-exact")
    selected=select(names,rows,PAPER)
    if cues is not None:
        if panel!="photos":raise ValueError("the cue subset requires photos")
        selected=restrict_photos(selected,cues)
    return report(selected,"rows" if counts else "groups",counts)


def format_report(label,roles,result):
    b,h,a=roles
    v=result["totals"]
    def score(key):
        x=F(v[key])
        return str(x) if result["unit"]=="count" else format(float(x),".3f")
    def pct(key):
        if v[key] is None:return "undefined"
        hundredths=round(F(v[key])*10000)
        return f"{hundredths//100}.{hundredths%100:02d}%"
    def span(key):
        a,b=(F(z) for z in result["bounds"][key])
        if result["unit"]=="count":return f"[{a}, {b}]"
        return f"[{float(a):.6f}, {float(b):.6f}]"
    lines=[f"{label} | {result['records']} records in {result['groups']} groups | "
           f"{result['unit']}, equal {result['weight']}",
           f"  {b} {score('base')}   {h} {score('reference')}   {a} {score('candidate')}",
           f"  {h} gains {score('gain')} over {b} and loses {score('ref_lost')}.",
           f"  {a} keeps {score('kept')} of those gains ({pct('share')}), missing {score('missed')}.",
           f"  {a} adds {score('extra')} above both {b} and {h} and loses {score('cand_lost')} from {b}.",
           f"  {a} gains {score('other_gain')} over {b} ({pct('volume_ratio')} of the amount gained by {h}).",
           f"  {h} keeps {pct('reverse_share')} of the gains of {a}.",
           f"  Pairwise limits on shared credit, pooled {span('pooled')}, by group {span('grouped')}.",
           f"  Groups with distinct exact bounds {result['bounds']['unresolved']}.",
           f"  Net changes from {b} are {score('ref_net')} for {h} and {score('cand_net')} for {a}."]
    return "\n".join(lines)


def main():
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group()
    src.add_argument("--panel",choices=PANELS,help="one recorded comparison")
    src.add_argument("--csv",type=Path,help="your own score table")
    p.add_argument("--cues",choices=("supported","other"),help="subset of --panel photos only")
    p.add_argument("--roles",nargs=3,metavar=("BASE","REF","CAND"),help="names of three columns in your CSV")
    p.add_argument("--weight",choices=("rows","groups"),help="CSV weighting, default rows")
    p.add_argument("--counts",action="store_true",help="binary counts for your row-weighted CSV")
    p.add_argument("--json",action="store_true",help="exact values as rational strings, ratios as fractions")
    args=p.parse_args()
    if args.csv is None and (args.roles or args.weight or args.counts):
        p.error("use --csv to change roles, weighting or units")
    if args.cues and args.panel!="photos":p.error("--cues requires --panel photos")
    if args.csv is None:
        jobs={key:bundled(key,args.cues) for key in ([args.panel] if args.panel else PANELS[:3])}
        if args.cues:
            jobs={"photos-"+args.cues:jobs["photos"]}
        roles=PAPER
    else:
        roles=tuple(args.roles or CUSTOM)
        try:
            with args.csv.open(encoding="utf-8-sig",newline="") as f:
                jobs={"custom":report(table(f,roles),args.weight or "rows",args.counts)}
        except (ValueError,csv.Error,OSError) as e:
            p.error(str(e))
    if args.json:
        print(json.dumps({"roles":roles,"panels":jobs},sort_keys=True,allow_nan=False))
    else:
        print("Shared improvement before losses. Descriptive scores on matched records.\n")
        print("\n\n".join(format_report(k,roles,v) for k,v in jobs.items()))
        print("\nFor the paper's error checks and uncertainty, see SITE_CREDIT.md.")


if __name__=="__main__":
    main()
