"""Extra grades after six validated readings. Count lookups independently of runtime."""
import argparse
import json
from pathlib import Path

import anchor_screen as screen
import extra_readings as lookups
import factor_example as example
import factor_choices
from onset_example import pages,photos
import switch_effects as fx

PANELS=("familiar","single","7B-ANLS","Smol-ANLS","text")


def cost(rows):
    sets=lookups.needs(rows)
    result={task:len(items) for task,items in sets.items()}
    extra=sets["fixed"]-sets["marginals"]
    result["outside"]=len(extra)
    result["outside_by_cell"]={code:sum(q==code for _,q in extra) for code in ("101","010")}
    result["overlap"]=len(sets["fixed"]&sets["marginals"])
    result["all"]=2*len(rows)
    result["requests"]=len(rows)
    result["unique"]=len({uid for uid,_ in sets["combined"]})
    expected=set()
    for r in rows:
        # A fixed-profile lookup matters exactly if the two grades at its
        # endpoints give different signed totals for this record and task.
        for name,code in (("QP","101"),("PQ","010")):
            m,c=r.controls(name)
            x=screen.value(r.b,1,m,c) if code=="101" else screen.value(0,r.o,m,c)
            if x:expected.add((r.request,code))
    assert expected==sets["fixed"]
    assert result["marginals"]==result["singles"]+result["removals"]==2*sum(r.o>r.b for r in rows)
    assert result["combined"]==result["marginals"]+result["outside"]<=result["all"]
    return result


def analyze(root=example.ROOT,panels=PANELS):
    out={}
    for title in panels:
        runs={}
        if title=="text":assert factor_choices.check(root)["checked"]==1808
        for mode in ("primary","exchange"):
            alt=mode=="exchange"
            if title in ("familiar","single"):
                p,q=photos(title,alt,root)
            elif title=="text":
                data=list(example.readings(root,alt))
                p,q=(list(example.columns(data,name)) for name in "PQ")
            else:
                if alt:continue
                name,grade=title.split("-")
                assert grade=="ANLS"
                p,q=pages(name,False,root)
            rows=screen.linked(p,q)
            result=cost(rows)
            if title=="text":
                full=list(fx.full(example.columns(data,"full")))
                dense=fx.evaluate(full)["corrections"]
                checked={}
                for task in lookups.TASKS:
                    packet=lookups.fill_from_grid(rows,task,full)
                    status=lookups.evaluate(rows,task,packet)
                    assert result[task]==status["grade_requests"]
                    assert status["gain"]==dense["eligible"]
                    for k in fx.PAIRS:
                        a,b=k[0],k[2]
                        for name,t in (("singles","alone"),("removals","removal")):
                            if name in status:
                                values=status[name]
                                assert values[a]-values[b]==dense["contrasts"][k][t]
                    for k,i in fx.BIT.items():
                        for key,col in (("singles",i),("removals",7-i)):
                            if key in status:
                                total=sum(weight*(v[7] if not v[0] else 0)*
                                          (v[col] if key=="singles" else 1-v[col])
                                          for _,_,_,weight,v in full)
                                assert status[key][k]==total
                    if "corrections" in status:assert status["corrections"]==dense
                    if "fixed_points" in status:
                        answer=screen.filled(rows,"fixed",example.packet(data,"fixed"))
                        assert status["fixed_points"]==answer["points"]
                    checked[task]=status
                result["replay"]=checked
            runs[mode]=result
        out[title]=runs
    return json.loads(json.dumps(out,default=str,allow_nan=False))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep assertions enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=example.ROOT)
    p.add_argument("--panel",choices=PANELS,action="append")
    a=p.parse_args()
    print(json.dumps(analyze(a.root,a.panel or PANELS),sort_keys=True))
