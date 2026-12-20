"""Every setting, grade and joint contrast for allocating all sites to one page."""
from fractions import Fraction as F
from main_tables import emit, LOCATORS
from series import load, write

MID=r"\midrule"
MODELS=(("hpeval7","7B"),("hpevals","Smol"))
ARMS=("000","001","Keep","H","101","X","111","Z")
NAME={"H":"Hard"}
TERM=("X-H","Z-H","H-111","X-101","X-Keep","Z-111","X-Z")
KEPT=tuple("kept."+v for v in TERM if not v.endswith("-111"))


def number(v,signed=False,d=2):
    if v is None:return "--"
    x=round(float(v),d)
    if not x:x=0.
    return "$"+("+" if signed and x>0 else "")+f"{x:.{d}f}"+"$"


def interval(lo,hi):
    if lo is None and hi is None:return "--"
    assert lo<=hi
    return "$["+number(lo)[1:-1]+","+number(hi)[1:-1]+"]$"


def levels(p):
    rows=[]
    for k in ARMS:
        row=[NAME.get(k,k)]
        for key,_ in MODELS:
            for grade in ("score","exact"):
                a=p[key][grade]
                for block in (a,a["without_repeats"]):
                    assert 0<=block["kept"][k]<=block["kept"]["111"]
                    row.extend(number(block[f][k]) for f in ("all","kept"))
        rows.append(row)
    titles=["7B ANLS","7B exact","Smol ANLS","Smol exact"]
    emit("hard-page-levels","l"+"r"*16,[
        "& "+" & ".join(r"\multicolumn{4}{c}{"+k+"}" for k in titles)+r" \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(lr){14-17}",
        "Rule & "+" & ".join(["All & Kept & Uniq. & Kept"]*4)+r" \\"],
        rows,["hard-page/panels/*/score","hard-page/panels/*/exact"],3.35,"footnotesize",1.08)


def marks(p):
    rows=[]
    for key,label in MODELS:
        if rows:rows.append(MID)
        for name,size in (("flags",8),("all_flags",18)):
            v=p[key][name]
            t=v["free"]
            assert t["denominator"]==831*size
            rows.append([label,size,t["denominator"]]+[v[m]["calls"] for m in
                        ("first","tie","cap","stop32","free")]+[t[m] for m in
                        ("inputs","records","components")])
    emit("hard-page-flags","l"+"r"*10,[
        r"Reader & Cols. & Calls & First & Tie & Cap & Stop & Either & Inputs & Records & Groups \\"],
        rows,["hard-page/panels/*/flags","hard-page/panels/*/all_flags"],4.15,"small",1.02)


def forfeits(p):
    rows=[]
    for key,label in MODELS:
        for k in ("H","Z"):
            a=p[key]["score"]
            e=p[key]["exact"]
            t="kept."+k+"-111"
            assert t not in a["intervals"] and a["effects"][t]==-a["forfeited"][k]
            assert a["forfeited_bounds"][k][0]>=0
            rows.append([label,NAME.get(k,k),number(a["kept"]["111"]),number(a["kept"][k]),
                         number(a["forfeited"][k]),interval(*a["forfeited_bounds"][k]),
                         number(e["kept"]["111"]),number(e["kept"][k]),number(e["forfeited"][k])])
    emit("hard-page-forfeits","llrrrrrrr",[
        r"& & \multicolumn{4}{c}{ANLS} & \multicolumn{3}{c}{Exact match} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}",
        r"Reader & Rule & Gains & Kept & Missed & Range & Gains & Kept & Missed \\"],
        rows,["hard-page/panels/*/score/forfeited_bounds","hard-page/panels/*/score","hard-page/panels/*/exact"],6.25,"small",1.045)


def tests(p):
    rows=[]
    for key,label in MODELS:
        a=p[key]["score"]
        assert set(a["intervals"])==set(TERM+KEPT)
        for group,terms in (("All",TERM),("Kept",KEPT)):
            if rows:rows.append(MID)
            for term in terms:
                t=a["intervals"][term]
                l,r=term.split(".")[-1].split("-")
                title=NAME.get(l,l)+" minus "+NAME.get(r,r)
                exact=a["estimates_exact"]
                assert F(exact["gains"][term])-F(exact["losses"][term])==F(t["value_exact"])
                mark={1:"$+$",-1:"$-$",0:"open",None:"c"}[t["direction"]]
                rows.append([label,group,title,number(a["gains"][term]),number(a["losses"][term]),
                             number(t["value"],True),number(t["se"],d=3),interval(t["low"],t["high"]),
                             interval(*t["bounds"]),mark])
    emit("hard-page-family","lllrrrrrrr",[
        r"Reader & Set & Contrast & Up & Down & Net & SE & Band & Regrade & Sign \\"],
        rows,["hard-page/panels/*/score/intervals","hard-page/panels/*/score","hard-page/bootstrap"],4.15,"small",1.02)


def render(packet):
    assert packet["arms"]==list(ARMS) and packet["terms"]==list(TERM+KEPT)
    assert packet["bootstrap"]["contrasts"]==24
    for f in (levels,marks,forfeits,tests):f(packet["panels"])
    write("hard-page-tables",LOCATORS)


if __name__=="__main__":
    render(load("hard-page"))
