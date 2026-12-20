"""Table counts from the saved decisions and anonymous grade ledgers.

The optional flag --indices WORK reads the local indexes made by the rerun
pipeline. Without them it uses the included aggregate selection counts.
"""
import sys, argparse, json
from pathlib import Path
from itertools import product
from main_tables import emit, LOCATORS, NAMES
from series import load, write, source, HERE, IN, SETS, READERS

sys.path.insert(0, str(HERE.parent/"reproduction"/"rerun"/"programs"))
from cord_design import eligible,amount
from menu_design import distinct,menus
from polar_design3 import photo_groups
from mp_design import group_rows, inventory
from native_pairs_design import grouped
from fraction_design import widths,schedule
from strength_design import recipe


def inputs(work):
    def idx(tag):
        return json.loads((work/tag/"index.json").read_bytes())
    v=idx("photo_data")
    photos,stats=photo_groups(v,idx("photo_audit"))
    stats.update(all_questions=v["total_questions"],all_pairs=v["total_pairs"],
                 evaluation=len(photos[16:]), disjoint_eval=sum(z[0]["disjoint"] for _,z in photos[16:]))
    assert stats["selected"]==len(photos)
    c=idx("cord_data")
    usable,q=eligible(c)
    for part,arr in usable.items():
        pairs=menus(c,part,2)
        q[part].update(with_cue=len(distinct(arr)),pairs=len(pairs),
                       different=sum(amount(a["totals"][0])!=amount(b["totals"][0])
                                     for _,(a,b),_,_ in pairs))
    allq=idx("mp_data")["rows"]
    g=group_rows(allq)
    long=inventory(allq)
    chosen=grouped(allq)
    orders=[z for group in chosen for z in group["galleries"]]
    selected=[(tuple(z["pages"]),a["qsha"],a["qid"]) for z in orders for a in z["items"]]
    doc=dict(records=len(allq),groups=len(g),earlier=len(long),two=sum(x["n"]==2 for x in allq),
             with_two=sum(any(z["n"]==2 for z in y) for y in g.values()), retained=len(chosen),
             displays=len(orders),questions=len(selected),distinct=len({y[:2] for y in selected}))
    assert len({y[2] for y in selected})==len(selected)
    return dict(photos=stats,receipts=q,documents=doc)


def panels(c):
    v=load("series")["units"]
    assert [v[z]["groups"] for z in SETS]==[c["photos"]["evaluation"],c["receipts"]["test"]["pairs"],
                                           c["documents"]["retained"],c["receipts"]["train"]["pairs"]]
    assert v["kdeval"]["records"]==c["documents"]["questions"]
    rows=[]
    for key in SETS:
        x=v[key]
        n=x["sites_per_image"]
        a,b=[source(key+r)["examples"] for r in READERS]
        compare=lambda r: (r["group"],r["slot"],r["annotated"])
        assert list(map(compare,a))==list(map(compare,b))
        assert x["records"]==len(a)
        assert x["preview_errors"]==sum(r["slot"]!=r["annotated"] for r in a)
        assert n==(768 if key=="kdeval" else 384)
        displays=c["documents"]["displays"] if key=="kdeval" else 2*x["groups"]
        rows.append([NAMES[key], x["groups"], displays, format(len(a),","), n, 384 if n==768 else 96,
                     x["preview_errors"]])
    emit("panels","lrrrrrr",
         [r"Panel & Grp. & Ord. & Req. & $N$ & Prev. & Miss \\"],
         rows,["cohort-counts","series/units"],2.5,"footnotesize",1.08)
    total=sum(x["records"] for x in v.values())
    return total


def runs(n):
    rows=[]
    total=0
    for m in (384,768):
        sched=[schedule(m,u) for u in widths(m)]
        assert [len(t["outputs"]) for t in sched]==[14,14,14,7]
        assert [len(t["sizes"]) for t in sched]==[3]*4
    for lab,runs,req in [
        ("Sweep", [("1--3",3,14,3),("4",3,7,1)],n),
        ("Repeat",[("1",9,50,1),("4",9,25,1)],1488)]:
        for j,(step,choices,calls,mult) in enumerate(runs):
            if lab=="Repeat":
                assert len(recipe(96 if j==0 else 384)["actions"])==calls
            amount=req*len(READERS)*mult*calls
            rows.append([lab if j==0 else "",step,choices,calls,format(req,","),format(amount,",")])
            total+=amount
    assert total==2*(49*n+75*1488)
    emit("recipes","lcrrrr",
         [r"Layout & Width & Masks & Suffix & Req. & Outputs \\"],
         rows,["series/units","fraction_design.schedule","strength_design.recipe"],3.0,"footnotesize",1.08)
    print("Rows across both readers:", n*2*49, n*2*28, 1488*2*75)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    opt=argparse.ArgumentParser()
    opt.add_argument("--indices",type=Path)
    work=opt.parse_args().indices
    if work:
        data=inputs(work)
        if not (IN/"cohort-counts.json").exists():
            write("cohort-counts",data)
        assert load("cohort-counts")==data
    c=load("cohort-counts")
    print(c)
    runs(panels(c))
    write("protocol-tables",LOCATORS)
