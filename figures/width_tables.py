"""Width tables in the supplement. Retain all unique settings and every family."""
from itertools import product
from collections import Counter
from main_tables import emit, band, fmt, pt, LOCATORS, NAMES
from series import load, write, FIELDS, SETS, READERS, SCHEDULES, same

SERIES = load("series")
LEVELS = SERIES["series"]
AX = load("recovery-across")
RX = load("gain-ratios")
SX = load("recovery-scales")
FLAGS = {"score":"D","exact":"L"}
TAGS = {"f1":"F1","n1":"N1","n4":"4"}
MODES = {"fixed":"F","native":"N"}
R = [*product(SETS, READERS)]
SHORT = dict(zip(SETS, ("Photo", "Test", "Doc.", "Train"), strict=True))


def span(x,y,d=2):
    assert x<=y
    return "$["+pt(x,d)+","+pt(y,d)+"]$"


def label(panel,size,show=True,small=False):
    return [(SHORT if small else NAMES)[panel] if show else "", size+"B" if show else ""]


def distinct(f,base):
    held = LEVELS[f][base+".fixed"]
    nat = LEVELS[f][base+".native"]
    assert held[3]==nat[3]
    v = held[:3]+nat
    assert [x["tag"] for x in v]==["f1","f2","f3","n1","n2","n3","n4"]
    return v


def levels():
    for f in FIELDS:
        rows = []
        for panel,r in R:
            if rows:
                rows.append(r"\addlinespace[2.3pt]")
            n = SERIES["units"][panel]["sites_per_image"]
            for i,t in enumerate(distinct(f,panel+r)):
                k = t["width"]
                total = n if i<3 else k
                assert k<=n and (i!=6 or k==n)
                same(t["overall"], t["M"]-t["C"])
                same(t["O"]-t["B"],t["gain"]-t["loss"])
                same(t["ratio"]*t["gain"],t["on_gains"])
                name = t["tag"].upper() if i<6 else "4"
                score = [t[u] for u in ("B","M","C","O","gain","loss","overall","on_gains","ratio")]
                rows.append([*label(panel,r,i==0),name,k,total,*[fmt(x) for x in score]])
        assert len(rows)==63
        emit("levels-"+f, "llcrrrrrrrrrrr",[
             r"Panel & Size & Run & $K$ & $T$ & B & M & C & O & $G$ & Loss & $A$ & $H$ & $R$ \\"],
             rows,["series/series/"+f,"series/units"],7.5,"footnotesize",.99)


from main_tables import paired_cells,paired_columns


def base_endpoints():
    rows = []
    for p,r in R:
        k = p+r
        if rows and r=="3":
            rows.append(r"\addlinespace[2pt]")
        for j,(tag,run) in enumerate(TAGS.items()):
            row = [*label(p,r,j==0,True),run]
            for f in FIELDS:
                v = next(t for t in distinct(f,k) if t["tag"]==tag)
                for arg,col in [("all","overall"),("gain","on_gains")]:
                    t = AX[f]["components"]["terms"][k+"."+tag+"."+arg]
                    same(t["estimate"],v[col])
                    row.extend(paired_cells(t))
            rows.append(row)
    emit("width-bases","llc"+paired_columns(4),[
         r"& & & \multicolumn{4}{c}{Default} & \multicolumn{4}{c}{Literal} \\",
         r"Panel & Size & Run & $A$ & 95\% limits & $H$ & 95\% limits & $A$ & 95\% limits & $H$ & 95\% limits \\"],
         rows,["recovery-across/{score,exact}/components/terms/*.{f1,n1,n4}.{all,gain}"],
         6.6,"footnotesize",.941)


def changes():
    rows = []
    gaps = []
    for p,r in R:
        if rows and r=="3":
            rows.append(r"\addlinespace[2pt]")
            gaps.append(r"\addlinespace[2pt]")
        for f,mode in product(FIELDS,SCHEDULES):
            k = p+r+"."+mode
            top = mode=="fixed"
            cols = [*label(p,r,top and f=="score",True),FLAGS[f] if top else "", MODES[mode]]
            c = AX[f]["change"]["terms"][k+".change"]
            s,e = [AX[f]["components"]["terms"][k+"."+term] for term in ("shared","composition")]
            z = RX[f]["ratios"]["terms"][k]
            a = [RX[f]["adjacent"]["terms"][k+"."+str(j)] for j in (1,2,3)]
            same(c["estimate"],s["estimate"]+e["estimate"])
            same(c["estimate"],sum(q["estimate"] for q in a))
            v = LEVELS[f][k]
            same(z["estimate"],v[-1]["ratio"]-v[0]["ratio"])
            for j,x in enumerate(a):
                same(x["estimate"],v[j+1]["on_gains"]-v[j]["on_gains"])
            rows.append([*cols,*[value for t in (c,s,e,z) for value in paired_cells(t)]])
            gaps.append([*cols,*[value for t in a for value in paired_cells(t)]])
    emit("width-shifts","llcc"+paired_columns(4),[
         r"Panel & Size & Grade & Total & $\Delta H$ & 95\% limits & $S$ & 95\% limits & $E$ & 95\% limits & $\Delta R$ & 95\% limits \\"],
         rows,["recovery-across/{score,exact}/{change,components}/terms","gain-ratios/{score,exact}/ratios/terms"],
         6.25,"footnotesize",.941)
    emit("width-adjacent","llcc"+paired_columns(3),[
         r"Panel & Size & Grade & Total & \multicolumn{2}{c}{12.5 to 25} & \multicolumn{2}{c}{25 to 37.5} & \multicolumn{2}{c}{37.5 to 50} \\"],
         gaps,["gain-ratios/{score,exact}/adjacent/terms"],11.35,"footnotesize",1.01)


def limits():
    rows = []
    for p,r in R:
        if rows and r=="3":
            rows.append(r"\addlinespace[2pt]")
        for mode in SCHEDULES:
            k = p+r+"."+mode
            u, v, w = [SX["score"][k][f] for f in ("fixed","caps","first")]
            cond = SX["exact"][k]["first"]
            assert cond["calls"]==w["calls"] and cond["requests"]==w["requests"]
            same(cond["lower"],cond["monotone_low"])
            same(cond["upper"],cond["monotone_high"])
            same(u["lower"],AX["score"]["change"]["terms"][k+".change"]["estimate"])
            for t in (u,v,w):
                assert t["monotone_low"]>0 and t["monotone_low"]<=t["lower"]+1e-12
                assert t["upper"]<=t["monotone_high"]+1e-12
            ranges = [span(t["monotone_low"],t["monotone_high"]) for t in (u,v,w,cond)]
            rows.append([*label(p,r,mode=="fixed",True),MODES[mode], v["calls"],w["calls"],w["requests"], *ranges])
    emit("width-limits","llcrrrrrrr",[
         r"& & & \multicolumn{3}{c}{Flags} & \multicolumn{3}{c}{Default} & Literal \\",
         r"Panel & Size & Total & Caps & Union & Req. & Fixed & Caps free & Union free & Union free \\"],
         rows,["recovery-scales/{score,exact}"],7.2,"footnotesize",1.01)


def verify():
    for f in FIELDS:
        cnt = lambda t: (len(t),sum(u["estimate"]>1e-14 for u in t.values()),
                         sum(u["low"]>0 for u in t.values()),sum(u["high"]<0 for u in t.values()))
        x,y=AX[f],RX[f]
        assert x["draws"]==y["draws"]==100000 and x["seed"]==y["seed"]==261323 and y["singular_draws"]==0
        family = [x["change"], x["components"], y["ratios"], y["adjacent"]]
        assert [len(u["terms"]) for u in family]==[16,80,16,48]
        for z in family:
            for t in z["terms"].values():
                same(t["estimate"]-z["critical"]*t["sd"],t["low"])
                same(t["estimate"]+z["critical"]*t["sd"],t["high"])
        print(f, [cnt(z["terms"]) for z in family])
        print("S",cnt({k:v for k,v in x["components"]["terms"].items() if k.endswith(".shared")}),
              "rescaling R", dict(Counter(t["scales"]["verdict"] for t in y["paths"].values())))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without optimization.")
    verify()
    levels()
    base_endpoints()
    changes()
    limits()
    write("width-tables",LOCATORS)
    print(list(LOCATORS))
