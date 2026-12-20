"""Ask only for extra grades that can change the requested numerical outputs."""
from fractions import Fraction as F
import argparse
import csv
import json
import anchor_screen as screen
from role_compare import convert,from_paths
import switch_effects as marginal

VERSION="extra-readings-1"
TASKS=("singles","removals","marginals","combined")


def needs(rows):
    """The six known outcomes alone determine all five sets of grade keys."""
    add={(r.request,"010") for r in rows if r.b<r.o}
    drop={(uid,"101") for uid,_ in add}
    fixed=set(screen.demand(rows,"fixed"))
    return dict(singles=add,removals=drop,marginals=add|drop,fixed=fixed,combined=add|drop|fixed)


def plan(rows,task="combined"):
    if task not in TASKS:raise ValueError("unsupported target")
    jobs=needs(rows)
    return dict(format=VERSION,task=task,input_sha256=screen.fingerprint(rows,VERSION+"-"+task),
                records=len(rows),width=rows[0].width,queries=[
                    dict(request=uid,read=code,grade=None) for uid,code in sorted(jobs[task])])


def fill_from_grid(rows,task,full):
    """For checking a measured collection only. Plan before reading the full grid."""
    packet=plan(rows,task)
    known={r.request:r for r in rows}
    signals={}
    for g,uid,width,weight,values in full:
        if uid not in known or uid in signals:raise ValueError("unexpected grid request")
        r=known[uid]
        if (r.group,r.width,r.weight)!=(g,width,weight):raise ValueError("grid metadata differs")
        if (r.b,r.mq,r.mp,r.cp,r.cq,r.o)!=tuple(values[i] for i in (0,1,3,4,6,7)):
            raise ValueError("known readings differ")
        signals[uid]=values
    if known.keys()!=signals.keys():raise ValueError("incomplete grid")
    for q in packet["queries"]:
        # Fractions are used only by the internal replay. User input is decimal.
        q["grade"]=signals[q["request"]][int(q["read"],2)]
    return packet


def parse(rows,task,packet):
    ref=plan(rows,task)
    if type(packet)!=dict or set(packet)!=set(ref):raise ValueError("unexpected packet")
    for name,v in ref.items():
        if name!="queries" and (type(packet[name])!=type(v) or packet[name]!=v):
            raise ValueError("packet mismatch for "+name)
    if type(packet["queries"])!=list:raise ValueError("expected query array")
    wanted={(q["request"],q["read"]) for q in ref["queries"]}
    results={}
    for i,q in enumerate(packet["queries"],1):
        if type(q)!=dict or set(q)!={"request","read","grade"}:raise ValueError("unexpected query keys")
        k=q["request"],q["read"]
        if not all(type(t)==str for t in k) or k not in wanted:raise ValueError("unexpected or duplicate key")
        wanted.remove(k)
        val=q["grade"]
        if type(val)==F:
            if not 0<=val<=1:raise ValueError("unbounded replay grade")
            results[k]=val
        else:results[k]=screen.checked_grade(val,i)
    if wanted:raise ValueError("missing lookup")
    return results


def evaluate(rows,task,packet):
    values=parse(rows,task,packet)
    total=[F(0) for _ in range(8)]
    cache={}
    def pull(uid,code):
        if (uid,code) not in cache:cache[uid,code]=values[uid,code]
        return cache[uid,code]
    for r in rows:
        if r.o<=r.b:continue
        y=[r.b,r.mq,None,r.mp,r.cp,None,r.cq,r.o]
        if task!="removals":y[2]=pull(r.request,"010")
        if task!="singles":y[5]=pull(r.request,"101")
        for i,x in enumerate(y):
            if x is not None:total[i]+=r.weight*max(0,min(r.o,x)-r.b)
    report=dict(task=task,requests=len(rows),grade_requests=len(values),gain=total[7],
                units="points over all groups")
    if task!="removals":
        report["singles"]={k:total[i] for k,i in marginal.BIT.items()}
    if task!="singles":
        report["removals"]={k:total[7]-total[7-i] for k,i in marginal.BIT.items()}
    if task in ("marginals","combined"):
        report["corrections"]=marginal.contrast(total,total[7])
    if task=="combined":
        report["fixed_points"]=screen.evaluate(rows,"fixed",pull)["points"]
    assert cache==values
    return report


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep assertions enabled")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files",nargs=2,metavar="CSV",help="P and Q in that order")
    cli.add_argument("--task",choices=TASKS,default="combined")
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--filled",metavar="JSON",help="score your completed query packet")
    mode.add_argument("--replay",metavar="CSV",help="check against an existing full grid")
    cli.add_argument("--exact",action="store_true",help="write fraction strings")
    args=cli.parse_args()
    try:
        rows=screen.linked(*from_paths(args.files))
        if args.filled is not None:
            with open(args.filled,encoding="utf-8-sig") as f:packet=screen.decode_packet(f)
            report=evaluate(rows,args.task,packet)
        elif args.replay is not None:
            with open(args.replay,encoding="utf-8-sig",newline="") as f:
                packet=fill_from_grid(rows,args.task,marginal.full_file(f))
            report=evaluate(rows,args.task,packet)
        else:report=plan(rows,args.task)
        print(json.dumps(report,default=lambda x:convert(x,args.exact),indent=2,allow_nan=False))
    except (csv.Error,ValueError,OverflowError,OSError) as err:
        cli.error(str(err))
