"""The O to Z to Hard path with one linked question set per measurement."""
from fractions import Fraction as F
from main_tables import emit,LOCATORS
from matched_s_tables import MID
from paired_bootstrap_tables import percentage
from series import load,write

PANELS=(("photos","Photos"),("hpeval7","Pages 7B"),("hpevals","Pages Smol"))
COUNTS=("O","Z","Hard","G","R","extra","lost_h","lost_z","h_over_z")


def number(s,photo,diff=False):
    x=F(s)
    if photo:
        assert x.denominator==1
        return format(int(x),"+d" if diff and x else "d")
    if abs(x)*200<1 and x!=0:return ("+" if x>0 else "-")+r"{<}0.01"
    return format(float(x),"+.2f" if x and diff else ".2f")


def span(a,b,photo):
    assert a<=b
    return "$["+number(a,photo)+","+number(b,photo)+"]$"


def render(x):
    levels=[]
    tests=[]
    for name,label in PANELS:
        p=x["panels"][name]
        y=p["counts"]
        photo=name=="photos"
        v={k:F(x) for k,x in y.items()}
        assert 0<=v["G"]-v["R"]<=v["h_over_z"]
        assert v["O"]+v["G"]-v["lost_h"]==v["Hard"]
        assert v["O"]+v["R"]+v["extra"]-v["lost_z"]==v["Z"]
        row=[label,p["records"],p["preview_errors"],p["marked"]]
        row+=["$"+number(y[k],photo)+"$" for k in COUNTS]
        for k in ("net_share","gross_share"):
            row.append(f"{float(100*v[k]):.1f}" if k in v else "--")
        levels.append(row)
        if tests:tests.append(MID)
        for term in ("D","N","C"):
            q=p["family"][term]
            a,lo,hi=map(F,q["net"])
            r=F(q["radius"])
            assert a==v[term] and q["denominator"]==180 and lo<=a<=hi
            n=q["total"] if photo else q["draws"]
            if photo:assert 180*q["below"]<179*n<=180*q["through"]
            else:assert q["below"]<x["order"]<=q["through"]
            assert q["sign"]==int(a>r and lo>0)-int(a< -r and hi<0)
            mark={-1:"$-$",0:"open",1:"$+$"}[q["sign"]]
            tests.append([label,term,"$"+number(a,photo,True)+"$","$"+number(r,photo)+"$",
                          span(a-r,a+r,photo),span(lo,hi,photo),
                          percentage(q["below"],n),percentage(q["through"],n),mark])
    emit("site-credit-levels","l"+"r"*14,[
        r"Panel & $n$ & Err. & Flag & O & Z & Hard & $G$ & $J$ & Extra & $L_h$ & $L_z$ & $W$ & Net \% & Gross \% \\"],
        levels,["site-credit/panels/*/counts","site-credit/panels/*/marked"],3.1,"small",1.08)
    emit("site-credit-family","llrrrrrrr",[
        r"Panel & Test & Value & $r$ & Band & Regrade & Below & Through & Sign \\"],
        tests,["site-credit/panels/*/family"],5.5,"small",1.04)
    main=[]
    for name,label in PANELS:
        b=x["panels"][name]
        c=b["counts"]
        photo=name=="photos"
        sign=b["family"]["C"]["sign"]
        side={1:"Above",-1:"Below",0:"Open"}[sign]
        g=F(c["G"])
        j=F(c["R"])
        u=j+F(c["extra"])
        def level(value):
            return "$"+(number(value,True) if photo else format(float(value),".3f"))+"$"
        def percent(num,den):
            return f"{float(100*num/den):.1f}" if den>0 else "--"
        main.append(["Photos 7B" if photo else label,level(g),level(u),level(j),
                     percent(u,g),percent(j,g),percent(j,u),side])
    emit("site-credit-main","lrrrrrrc",[
        r"Panel & $G$ & $U$ & $J$ & $U/G$ & $J/G$ & $J/U$ & Half \\"],
        main,["site-credit/panels/*/counts","site-credit/panels/*/family/C"],2.65,"small",1.12)
    write("site-credit-tables",LOCATORS)


if __name__=="__main__":
    render(load("site-credit"))
