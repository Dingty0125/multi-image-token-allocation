"""Post hoc changes in the frequency of annotation disagreements."""
from fractions import Fraction as F

from main_tables import emit, LOCATORS
from series import load, write

PANELS=(("photos","Photos 7B"),("hpeval7","Pages 7B"),("hpevals","Pages Smol"))
RULES=(("recorded","Original"),("flags","Flags"),("scale","Scale"),("joint","Both"))


def fmt(v,digits=2):
    x=F(v)
    assert not x or round(float(x),digits)
    return "$"+format(float(x),f".{digits}f")+"$"


def render(p):
    by=[]
    limits=[]
    cap=max(map(F,p["rates"].values()))
    for key,label in PANELS:
        panel=p["panels"][key]
        if by:
            by.append(r"\midrule")
            limits.append(r"\midrule")
        for name,slot in (("match","Match"),("miss","Miss")):
            row=panel[name]
            y=row["observed"]
            g,r=map(F,[y["G"],y["R"]])
            assert 2*r-g==F(y["C"])
            by.append([label,slot,format(row["n"],","),row["marked"],fmt(100*F(row["mass"]),3),
                       fmt(g,3),fmt(r,3),fmt(100*r/g) if g else "--",fmt(y["C"],3),
                       fmt(y["low"],3),fmt(y["high"],3)])
        for k,t in RULES:
            line=[label,t]
            for end in ("lower","upper"):
                v=panel["interval"][k][end]
                assert F(v["q"]) in (0,cap) and 2*F(v["R"])-F(v["G"])==F(v["C"])
                line.extend([fmt(v["C"],3),"D" if F(v["q"]) else "0",
                             "--" if v["cut"]=="original" else "$"+v["cut"]+"$",
                             fmt(v["G"],3),fmt(v["R"],3)])
            limits.append(line)
    emit("preview-mix-parts","ll"+"r"*9,[
        r"Panel & Choice & $n$ & Flag & Mass (\%) & $G$ & $J$ & Kept (\%) & $C$ & Low & High \\"],
        by,["preview-mix/panels/*/{match,miss}"],4.1,"small",1.07)
    emit("preview-mix-limits","ll"+"r"*10,[
        r"& & \multicolumn{5}{c}{Lowest contrast} & \multicolumn{5}{c}{Highest contrast} \\",
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
        r"Panel & Freedom & $C$ & $q$ & Cut & $G$ & $J$ & $C$ & $q$ & Cut & $G$ & $J$ \\"],
        limits,["preview-mix/panels/*/interval","preview-mix/rates"],4.0,"small",1.035)
    write("preview-mix-tables",LOCATORS)


if __name__=="__main__":
    render(load("preview-mix"))
