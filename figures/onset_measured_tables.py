"""Show the matched prefix experiment, retaining the same historical cohorts under both graders."""
import json
from math import isclose
import sys

from main_tables import emit, LOCATORS
from series import HERE, load, write

sys.path.insert(0,str(HERE.parent/"reproduction"))
from analysis import onset as o, onset_results as ar

PATHS=(("fixed","Fixed"),("native","Native"))
GRADES=(("score","D"),("literal","L"))
CONDITIONS=("history","QR","PR","QX","PX")
PAIRS=("history_QR","QR_PR","QX_PX","QR_QX","PR_PX")


def name(v):
    return "I" if v=="history" else v


def label(k):
    return r"$\to$".join(map(name,k.split("_")))


def same(a,b):
    assert type(a) is type(b)
    if type(a) is float:
        assert isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
    elif type(a) is dict:
        assert set(a)==set(b)
        for k,z in a.items():
            same(z,b[k])
    elif type(a) is list:
        for x,y in zip(a,b,strict=True):
            same(x,y)
    else:
        assert a==b


def join(z):
    return ", ".join(map(str,z))


def triple(t):
    assert t["joint"]+t["lost"]==t["first"] and t["joint"]+t["new"]==t["second"]
    return join(t[a] for a in ("joint","lost","new"))


def band(a):
    return "$["+format(a[0],".2f")+","+format(a[1],".2f")+"]$"


def cohort(data):
    rows=[]
    for sample,count in (("switches",55),("common",149)):
        for grade,g in GRADES:
            item=data["fixed"][grade]["history"][sample]
            assert item["n"]==count
            if rows:rows.append(r"\midrule")
            for v in CONDITIONS:
                col=item["cases"][v]
                t=col["all"]
                assert sum(t["states"].values())==t["n"]==count
                conditional=col["on_exact"]
                assert conditional["n"]==item["current_exact"]
                f=t["states"]["forward"]
                assert f<=t["two_successes"] and f==col["same_as_QR"]["forward"]["second"]
                if grade=="score" and sample=="switches" and v=="PR":
                    assert conditional["exact"]==item["joint_forward"]
                rows.append([count,g,name(v),*[t["states"][k] for k in o.LABELS],
                             t["pairs_forward"],t["clear_forward"],t["two_successes"],t["clear"],
                             conditional["exact"],conditional["n"]])
    emit("onset-cohort","rllrrrrrrrrrrrr",[
            r"& & & \multicolumn{3}{c}{Common} & \multicolumn{3}{c}{Gain missing} & \multicolumn{2}{c}{Forward} & & & \multicolumn{2}{c}{Same as I} \\",
            r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}\cmidrule(lr){14-15}",
            r"Set & Grade & Run & F & R & Other & Low & High & Both & Pairs & Clear & Two & Clear & Kept & Base \\"],
         rows,["onset-results/fixed/{score,literal}/history/{switches,common}"],3.3,"footnotesize",1.04)


def panels(data):
    out=[]
    matrices=[]
    overlaps=[]
    for path,p in PATHS:
        for grade,g in GRADES:
            d=data[path][grade]
            if out:
                for a in (out,matrices,overlaps):a.append(r"\midrule")
            for v in CONDITIONS:
                t=d["results"][v]
                f,r=t["forward"],t["reverse"]
                n=t["common_counts"]
                a=t["matrix"]
                assert n["n"]==t["common"]==sum(map(sum,a))
                assert n["n"]+t["low_only"]==t["low"] and n["n"]+t["high_only"]==t["high"]
                assert a[1][2]==f["n"] and a[2][1]==r["n"]
                assert t["W"]==2*(f["n"]-r["n"])
                assert t["S"]+t["E"]==t["deltaH"]==t["H_high"]-t["H_low"]
                out.append([p,g,name(v),t["low"],t["high"],n["n"],n["pairs"],
                            f["n"],f["pairs"],r["n"],r["pairs"],
                            *["$"+str(t[k])+"$" for k in ("H_low","H_high","W","S","E","deltaH")]])
                matrices.append([p,g,name(v),*map(join,a),t["clear"],n["clear"],f["clear"],r["clear"]])
            for k in PAIRS:
                z=d["comparisons"][k]
                for v,x in zip(k.split("_"),("first","second"),strict=True):
                    t=d["results"][v]
                    for m in ("low","high","common","forward","reverse"):
                        assert z[m][x]==(t[m] if m in ("low","high","common") else t[m]["n"])
                overlaps.append([p,g,label(k),*[triple(z[a]) for a in ("low","high","common","forward","reverse")],
                                 z["exact"],z["clear"],z["forward"]["clear_joint"],z["reverse"]["clear_joint"]])
    both="onset-results/{fixed,native}/{score,literal}/"
    emit("onset-panel","lll"+"r"*14,[
            r"& & & \multicolumn{4}{c}{Gains} & \multicolumn{2}{c}{Forward} & \multicolumn{2}{c}{Reverse} & \multicolumn{2}{c}{$H$} & \multicolumn{4}{c}{Change} \\",
            r"\cmidrule(lr){4-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}\cmidrule(lr){14-17}",
            r"Total & Grade & Run & Low & High & Both & Pairs & F & Pairs & R & Pairs & Low & High & $W$ & $S$ & $E$ & $\Delta H$ \\"],
         out,[both+"results"],2.9,"footnotesize",1.04)
    emit("onset-cells","lllrrrrrrrr",[
            r"& & & \multicolumn{4}{c}{96-site state and counts at 384 sites} & \multicolumn{4}{c}{Clear} \\",
            r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
            r"Total & Grade & Run & Neither & C only & M only & Both & All & Gains & F & R \\"],
         matrices,[both+"results/*/matrix",both+"results/*/clear"],3.8,"footnotesize",1.04)
    emit("onset-links","lllrrrrrrrrr",[
            r"& & & \multicolumn{5}{c}{Retained, lost, new} & & \multicolumn{3}{c}{Clear} \\",
            r"\cmidrule(lr){4-8}\cmidrule(lr){10-12}",
            r"Total & Grade & Runs & Low & High & Both & Forward & Reverse & Exact & All & F & R \\"],
         overlaps,[both+"comparisons"],2.8,"footnotesize",1.04)


def contrasts(data):
    rows=[]
    for path,p in PATHS:
        if rows:rows.append(r"\midrule")
        for j,metric in enumerate(o.STAT):
            lab=[r"$W$",r"$S$",r"$\Delta H$",r"$W_R-W_X$"][j]
            a,b=[data[path][grade]["contrasts"][metric] for grade,_ in GRADES]
            assert a["clear"]==b["clear"]
            ci=band([a["low"],a["high"]]) if a["low"] is not None else "--"
            def extract(t):
                assert t["bounds"][0]<=t["numerator"]<=t["bounds"][1]
                return ["$"+str(t["numerator"])+"$","$"+format(t["points"],".2f")+"$",
                        band([100*z/o.N for z in t["bounds"]])]
            rows.append([p,lab,a["clear"],*extract(a),ci,*extract(b)])
    emit("onset-contrasts","llrrrrrrrr",[
            r"& & & \multicolumn{4}{c}{Default} & \multicolumn{3}{c}{Literal} \\",
            r"\cmidrule(lr){4-7}\cmidrule(lr){8-10}",
            r"Total & Gap & Clear & Units & Points & Flags & 95\% limits & Units & Points & Flags \\"],
         rows,["onset-results/{fixed,native}/{score,literal}/contrasts","onset-results/bootstrap"],3.8,"footnotesize",1.08)


def render():
    ref=load("onset-results")
    result,_=ar.analyze(o.load(o.DATA/"oitrain3.json.gz"),o.load(o.DATA/"rktrain3.json.gz"))
    same(ref,json.loads(ar.dumps(result)))
    assert ref["n"]==1488 and ref["pairs"]==186 and ref["misses"]==16
    cohort(ref)
    panels(ref)
    contrasts(ref)
    write("onset-measured-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    render()
    print(list(LOCATORS))
