"""Show ratios for changes that retain the original successes, in both directions."""
from fractions import Fraction
import sys
from main_tables import emit, LOCATORS
from series import HERE,load,write
sys.path.insert(0,str(HERE.parent/"reproduction"))
from analysis import onset_added as a


def ratio(pair):
    n,d=pair
    assert d>0 and 0<=n<=d
    return f"{n}/{d}"


def render():
    data=load("onset-added")
    assert data==a.analyze()
    rows=[]
    for path,title,n in (("fixed","Fixed",55),("native","Native",37)):
        for grade,g in (("score","D"),("literal","L")):
            if rows:rows.append(r"\midrule")
            panel=data[path][grade]
            for label,size,first in (("original",str(n),"Q"),("all","1,488","Q"),("reverse","1,488","P")):
                u,b,j=(panel[label][k] for k in ("U","A","J"))
                assert u["observed"][1]==b["observed"][1]==j["observed"][1]
                bounds=lambda col:list(map(ratio,col["share"]))
                x,y=u["margin"]
                rows.append([title,g,size,first,ratio(u["observed"]),ratio(u["clear"]),f"$[{x},{y}]$",
                             *bounds(u),*bounds(b),ratio(j["observed"]),*bounds(j)])
            for metric in ("U","J"):
                lo=Fraction(*panel["all"][metric]["share"][0])
                hi=Fraction(*panel["reverse"][metric]["share"][1])
                assert (lo>hi)==(path=="fixed" or metric=="J")
    emit("onset-added","llrc"+"r"*10,[
         r" & & & & \multicolumn{5}{c}{All successes retained} & \multicolumn{2}{c}{Both gains too} & \multicolumn{3}{c}{Only C at 384 added} \\",
         r"\cmidrule(lr){5-9}\cmidrule(lr){10-11}\cmidrule(lr){12-14}",
         r"Total & Grade & Set & From & $U/L$ & Clear & $2U-L$ & Min & Max & Min & Max & $J/L$ & Min & Max \\"],
         rows,["onset-added","onset-changes/{fixed,native}/{score,literal}/{original,all}"],
         3.6,"footnotesize",1.08)
    write("onset-added-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    render()
    print(list(LOCATORS))
