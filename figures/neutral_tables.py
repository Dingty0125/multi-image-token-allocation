"""Levels, common-reference contrasts, numerical checks and layout changes for real pages."""
import math
from fractions import Fraction as F
from main_tables import LOCATORS,emit
from series import load,write

READERS=(("npeval7","7B"),("npevals","Smol"))
METRICS=(("score","A"),("exact","E"))
QUOTAS=("7","3")
SOURCE=["neutral-page/panels/*"]
CODES=("B","M","C","R","O")
TERMS=("RO","MC","MR","RC","KMC","KMR","KRC")


def points(x):
    assert math.isfinite(x)
    if not x:return "0.00"
    if not round(x,2):return r"0^{+}" if x>0 else r"0^{-}"
    return f"{x:.2f}"


def number(x):
    return "$"+points(x)+"$"


def limits(a,b):
    if a is None:
        assert b is None
        return "---"
    assert a<=b
    return "$["+points(a)+","+points(b)+"]$"


def levels(data):
    out=[]
    for key,name in READERS:
        for r in QUOTAS:
            for grade,label in METRICS:
                z=data["panels"][key][r][grade]
                assert z["records"]==834 and z["components"]==173 and z["kept"]["B"]==0
                out.append([name,r,label,*[z["positive"][k] for k in ("records","components")],
                            *[number(z["all"][x]) for x in CODES],
                            *[number(z["kept"][x]) for x in CODES[1:]]])
        if key=="npeval7":out.append(r"\midrule")
    emit("neutral-levels","lcc"+"r"*11,[
        r"& & &\multicolumn{2}{c}{Gain} & \multicolumn{5}{c}{Overall} & \multicolumn{4}{c}{Kept} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-10}\cmidrule(lr){11-14}",
        r"Reader & Ratio & Grade & $n$ & $g$ & 000 & 001 & 100 & 101 & 111 & 001 & 100 & 101 & 111 \\"],
        out,SOURCE,3.25,"footnotesize",1.045)


def effect(z,key):
    e=z["intervals"][key]
    lo,hi=e["bounds"]
    assert list(map(float,map(F,e["bounds_exact"])))==[lo,hi]
    assert "underflow" not in e and all(x or F(q)==0 for x,q in zip([lo,hi],e["bounds_exact"]))
    assert e["flag_direction"]==int(lo>0)-int(hi<0)
    if e["low"] is None:
        assert e["se"] is None and e["direction"] is None
    else:
        assert e["bootstrap_direction"]==int(e["low"]>0)-int(e["high"]<0)
        assert e["direction"]==(e["flag_direction"] if e["flag_direction"]==e["bootstrap_direction"] else 0)
    term=number(e["value"])
    if e["direction"]:term=r"\boldmath "+term
    return [term,limits(e["low"],e["high"]),limits(lo,hi),number(z["without_repeats"]["effects"][key])]


def contrasts(data):
    names={"RO":"101-111","MC":"001-100","MR":"001-101","RC":"101-100"}
    rows=[]
    for key,reader in READERS:
        for r in QUOTAS:
            if rows:rows.append(r"\midrule")
            for i,t in enumerate(TERMS):
                if i==4:rows.append(r"\addlinespace[2pt]")
                row=[reader if i==0 else "",r if i==0 else "",
                     "All" if i==0 else "Kept" if i==4 else "",
                     "$"+names[t[-2:]].replace("-",r"\!-\!")+"$"]
                for g,_ in METRICS:row+=effect(data["panels"][key][r][g],t)
                rows.append(row)
    h=r" & Net & Joint 95\% & Regrade & Drop"
    emit("neutral-tests","lclc"+"r"*8,[
        r"& & & & \multicolumn{4}{c}{ANLS} & \multicolumn{4}{c}{Exact agreement} \\",
        r"\cmidrule(lr){5-8}\cmidrule(lr){9-12}",
        r"Reader & Ratio & Set & Rows"+h+h+r" \\"],
        rows,SOURCE+["neutral-page/bootstrap/*"],2.45,"footnotesize",1.075)


def marks(data):
    out=[]
    for key,reader in READERS:
        obj=data["panels"][key]
        levels=[("All",obj["all_flags"])]+[(r,obj[r]["flags"]) for r in QUOTAS]
        for tag,d in levels:
            u=d["free"]
            assert u["denominator"]==831*(18 if tag=="All" else 5)
            out.append([reader,tag,u["denominator"],*[d[t]["calls"] for t in ("first","tie","cap")],
                        *[u[t] for t in ("calls","inputs","marked","records","components")]])
        if key=="npeval7":out.append(r"\midrule")
    emit("neutral-marks","lc"+"r"*9,[
        r"& & \multicolumn{5}{c}{Generations} & \multicolumn{4}{c}{Affected units} \\",
        r"\cmidrule(lr){3-7}\cmidrule(lr){8-11}",
        r"Reader & Rows & Total & First & Any & Cap & Free & Inputs & Grades & Records & Groups \\"],
        out,SOURCE,5.75,"small",1.05)


def drift(data):
    a=[];b=[]
    for key,reader in READERS:
        for t,title in (("both","Both"),("selected","Chosen")):
            x=data[key][t]
            d=x["traces"];g=x["grades"]
            a.append([reader,title,*[d[k] for k in ("fingerprints","changed_logits","rows","tokens","pred",
                     "margin","gaps","generated","first","tie","capped","flag")]])
            b.append([reader,title,*[g[k] for k in ("rows","first","tie","cap","flag","length","score","exact")]])
    emit("neutral-traces","ll"+"r"*12,[
        r"& & \multicolumn{2}{c}{First logits} & \multicolumn{10}{c}{Matched generated answers} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-14}",
        r"Reader & Rows & $n$ & Diff. & $n$ & IDs & Text & Gap & Gaps & Len. & First & Any & Cap & Free \\"],
         a,["neutral-links/*/*/traces"],4.45,"footnotesize",1.075)
    emit("neutral-grades","ll"+"r"*8,[
         r"Reader & Rows & $n$ & First & Any & Cap & Free & Length & ANLS & Exact \\"],
         b,["neutral-links/*/*/grades"],7.4,"small",1.075)


if __name__=="__main__":
    z=load("neutral-page")
    levels(z)
    contrasts(z)
    marks(z)
    drift(load("neutral-links"))
    write("neutral-tables",LOCATORS)
