"""Check the two-way page choice experiment before typesetting the split reads."""
from statistics import fmean
from main_tables import fmt,emit,LOCATORS
from width_tables import span
from series import load,write,same,READERS

BASE="channel-results"
D=load(BASE)
GRADE="default.score"
T=D["panels"][GRADE]
F=T["original"]
SOURCE=[BASE+"/readers/{3,7}/levels/"+GRADE,
        BASE+"/panels/"+GRADE+"/original/scores",BASE+"/panels/"+GRADE+"/by_case"]
NAMES={"00":"Own","10":"Sites","01":"Weights","11":"Both"}
CONTRASTS={"D10":"Sites","D01":"Weights","S-W":"Difference","D11":"Both","residual":"Excess"}
GAP=r"\addlinespace[2pt]"


def validate():
    assert D["primary"]==GRADE and (D["cases"],D["displays"],D["per_reader"])==(119,238,952)
    assert D["orientation"]["large"]["hits"]==874
    assert (F["groups"],F["draws"],F["seed"],F["planned"])==(119,10000,261330,24)
    assert F["applicable"]==len(F["scores"])==len(T["by_case"])==24
    for k,values in T["by_case"].items():
        assert len(values)==119
        z=F["scores"][k]
        same(z["est"],fmean(values))
        same(z["est"]-z["sim_lo"],F["critical"]*z["se"])
        same(z["sim_hi"]-z["est"],F["critical"]*z["se"])
        assert z["adverse_any"] <= z["adverse"]+1.e-11
        assert z["adverse"] <= z["est"]+1.e-11
        assert z["est"] <= z["favorable"]+1.e-11
        assert z["favorable"] <= z["favorable_any"]+1.e-11
    for r,free in zip(READERS,[569,524],strict=True):
        c=D["counters"][r]
        assert c["tie"]+c["cap"]-c["tie_cap"]==free and c["calls"]==952*9
        w=D["readers"][r]["levels"][GRADE]
        x=lambda k:F["scores"][r+"."+k]["est"]
        same(w["H.00"],w["G.00"])
        for k in ("10","01","11"):
            same(w["H."+k]-w["G."+k],x("D"+k))
        same(x("S-W"),x("D10")-x("D01"))
        for i in range(119):
            z=lambda k:T["by_case"][r+"."+k][i]
            same(z("S-W"),z("D10")-z("D01"))
        same(x("residual"),x("D11")-w["U_W"])


def main():
    validate()
    levels=[]
    contrasts=[]
    for r in READERS:
        if levels:
            levels.append(GAP)
            contrasts.append(GAP)
        w=D["readers"][r]["levels"][GRADE]
        for k,name in NAMES.items():
            h,g=w["H."+k],w["G."+k]
            levels.append([r+"B",name,fmt(h),fmt(g),fmt(h-g)])
        for k,name in CONTRASTS.items():
            z=F["scores"][r+"."+k]
            contrasts.append([r+"B",name,span(z["sim_lo"],z["sim_hi"]),
                              span(z["adverse_any"],z["favorable_any"])])
    emit("hybrid-levels","llrrr",[r"Size & Borrow & Aligned & Mixed & Gap \\"],levels,SOURCE,4.1)
    emit("hybrid-tests","llrr",[r"Size & Gap & 95\% limits & Free grades \\"],contrasts,SOURCE,2.7)
    write("hybrid-tables",LOCATORS)


if __name__=="__main__":
    assert __debug__
    main()
