"""Grade scales within the observed three-policy records."""
from fractions import Fraction as F

from main_tables import emit, LOCATORS
from series import load, write


def dec(v, digits=2):
    x=F(v)
    return "$"+format(float(x),f".{digits}f")+"$"


def cut(t):
    v=F(t)
    return "$"+str(v)+"$"


def render(x):
    rows=[]
    for key,model in (("hpeval7","7B"),("hpevals","Smol")):
        if rows:
            rows.append(r"\midrule")
        for name in ("all","single"):
            for unit,brief in (("components","Group"),("records","Record")):
                b=x[key][name][unit]
                assert b["unit"]==unit and b["scale"]==100
                t=b["exact"]
                ex=[F(t[j])*b["n"]/100 if unit=="records" else F(t[j]) for j in ("G","R","C")]
                if unit=="records":
                    assert all(k.denominator==1 for k in ex)
                g=[dec(z,0 if unit=="records" else 2) for z in ex]
                line=[model,b["n"],brief,len(b["steps"]),*g,dec(b["measured"]["C"])]
                for kind in ("minimum","maximum","free_minimum","free_maximum"):
                    r=b[kind]
                    line.extend([dec(r["C"],3),cut(r["threshold"])])
                    assert F(r["C"])==2*F(r["R"])-F(r["G"])
                rows.append(line)
    emit("credit-scale-grid","lrl"+"r"*13,[
        r"& & & & \multicolumn{3}{c}{Exact match} & ANLS & \multicolumn{4}{c}{Recorded grades} & \multicolumn{4}{c}{Allow flags to change} \\",
        r"\cmidrule(lr){5-7}\cmidrule(lr){8-8}\cmidrule(lr){9-12}\cmidrule(lr){13-16}",
        r"Reader & $n$ & Unit & Cuts & $G$ & $J$ & $C$ & $C$ & Min & $t$ & Max & $t$ & Min & $t$ & Max & $t$ \\"],
        rows,["credit-scale/{hpeval7,hpevals}/{all,single}/{components,records}"],3.3,"footnotesize",1.14)
    write("credit-scale-tables",LOCATORS)


if __name__=="__main__":
    render(load("credit-scale"))
