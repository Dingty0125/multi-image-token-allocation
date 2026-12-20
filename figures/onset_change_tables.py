"""Decompose switches observed at the question start that are absent at the earlier start."""
import sys
from main_tables import emit,LOCATORS
from series import HERE,load,write
sys.path.insert(0,str(HERE.parent/"reproduction"))
from analysis import onset_changes as c


def render():
    actual=load("onset-changes")
    other=load("onset-results")
    assert c.analyze()==actual
    rows=[]
    for path,title in (("fixed","Fixed"),("native","Native")):
        for grade,g in (("score","D"),("literal","L")):
            if rows:rows.append(r"\midrule")
            for name in ("original","all"):
                d=actual[path][grade][name]
                a,b=d["observed"],d["clear"]
                info=other[path][grade]
                if name=="all":
                    comp=info["comparisons"]["QR_PR"]["forward"]
                    assert (a["forward"],a["retained"],a["lost"])==(comp["first"],comp["joint"],comp["lost"])
                elif path=="fixed":
                    hist=info["history"]["switches"]
                    assert a["forward"]==hist["current_forward"] and a["retained"]==hist["joint_forward"]
                assert a["lost"]==sum(a["counts"].values())==a["forward"]-a["retained"]
                values=[a["counts"][k] for k in c.CATEGORIES]
                bounds=[f"$[{l},{u}]$" for l,u in (d["bounds"][k] for k in c.MEASURES)]
                rows.append([title,g,f'{a["n"]:,}',a["forward"],a["retained"],a["lost"],
                             *values,a["added"],b["lost"],b["added"],*bounds])
    emit("onset-changes","ll"+"r"*15,[
            r" & & & \multicolumn{3}{c}{Forward} & \multicolumn{5}{c}{Partition of losses} & & \multicolumn{2}{c}{Clear} & \multicolumn{3}{c}{Flag bounds} \\",
            r"\cmidrule(lr){4-6}\cmidrule(lr){7-11}\cmidrule(lr){13-14}\cmidrule(lr){15-17}",
            r"Total & Grade & Set & QR & Both & $L$ & Out & Fail & M & C & Both & $A$ & $L$ & $A$ & $L$ & $2A-L$ & $2J-L$ \\"],
         rows,["onset-changes","onset-results/{fixed,native}/{score,literal}/comparisons/QR_PR/forward"],
         2.4,"footnotesize",1.06)
    write("onset-change-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    render()
    print(list(LOCATORS))
