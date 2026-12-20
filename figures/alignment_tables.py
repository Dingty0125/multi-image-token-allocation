"""Exact sign checks and sharp per-table matching limits for the original grade panels."""
from collections import Counter
from itertools import product
from series import load,write,same,SETS,READERS,SCHEDULES,FIELDS
from main_tables import fmt,emit,LOCATORS
from width_tables import MODES,SHORT,FLAGS,span

ALIGN=load("alignment")
COUNT=load("improvement-count")
ORIGINAL=load("recovery-across")
TOUCH=load("threshold-intersection")
INPUTS=["alignment/{score,exact}/{tables,summary}",
        "improvement-count/{score,exact}/{tables,summary}",
        "recovery-across/{score,exact}/{components,change}/terms",
        "threshold-intersection/kdeval{3,7}.{fixed,native}/{score,exact}"]
INFO={"U":"Separate","F":"Any","K":"Count","P":"B and O","L":"All links"}
GAP=r"\addlinespace[2pt]"


def direction(interval):
    x,y=interval
    if x>0:return "+"
    if y<0:return "-"
    return "zero" if x==y else "open"


def joined(f):
    a=ALIGN[f]["tables"]
    c=COUNT[f]["tables"]
    assert a.keys()==c.keys() and len(a)==16
    out={}
    for tag in c:
        x,y=a[tag],c[tag]
        for k in ("binary","widths","requests","groups","delta"):assert x[k]==y[k]
        assert sum(y["histogram"].values())==y["groups"]
        assert sum(int(k)*n for k,n in y["histogram"].items())==y["improved_both"]
        assert sum(n for k,n in y["histogram"].items() if int(k))==y["positive_groups"]
        for k in "UPL":
            assert y["releases"][k].items()<=x["releases"][k].items()
        r={k:(y if k in INFO else x)["releases"][k] for k in "QAUFKPL"}
        if x["binary"]:assert r["K"]==r["P"]
        for i,item in enumerate(r.values()):
            for t in ("S","E"):
                lo,hi=item[t]
                assert lo<=hi and item["direction_"+t]==direction(item[t])
                if i:
                    l,h=list(r.values())[i-1][t]
                    assert l<=lo<=hi<=h
            same(item["S"][0]+item["E"][1],x["delta"])
            same(item["S"][1]+item["E"][0],x["delta"])
        same(ORIGINAL[f]["change"]["terms"][tag+".change"]["estimate"],x["delta"])
        for t,key in (("S","shared"),("E","composition")):
            same(ORIGINAL[f]["components"]["terms"][tag+"."+key]["estimate"],r["L"][t][0])
        out[tag]=dict(y,releases=r)
    for data,seq in ((ALIGN,"QAUPL"),(COUNT,"UFKPL")):
        for i,k in enumerate(seq):
            summary=data[f]["summary"][k]
            for t in "SE":
                counts=Counter(z["releases"][k]["direction_"+t] for z in out.values())
                assert counts==Counter(summary[t])
            if i:
                q=sum(z["releases"][k]["S"]!=z["releases"][seq[i-1]]["S"] for z in out.values())
                assert q==summary["strictly_narrower"]
    return out


def main():
    tables={f:joined(f) for f in FIELDS}
    small=[]
    for k,v in INFO.items():
        small.append([v,*[COUNT[f]["summary"][k][c]["+"] for f,c in product(FIELDS,"SE")]])
    emit("release-sign","lrrrr",[
        r" & \multicolumn{2}{c}{Default} & \multicolumn{2}{c}{Literal} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Records & Same & In/out & Same & In/out \\"],small,INPUTS,4.05)
    alpha=[];beta=[]
    for f,p in product(FIELDS,SETS):
        if alpha:
            alpha.append(GAP);beta.append(GAP)
        for r,m in product(READERS,SCHEDULES):
            z=tables[f][p+r+"."+m]
            x=z["releases"]
            if p!="kdeval" or f=="exact":assert z["binary"]
            key=[FLAGS[f],SHORT[p],r+"B",MODES[m]]
            disjoint=0
            if p=="kdeval":
                touched=TOUCH[p+r+"."+m][f]
                assert z["improved_both"]==touched["improved"]
                disjoint=touched["no_overlap"]
                assert disjoint==touched["touching"]+touched["separate"]
                assert disjoint+touched["intersection"]==touched["improved"]
            if z["binary"]:assert disjoint==0
            alpha.append([*key,z["positive_groups"],z["improved_both"],disjoint,fmt(z["delta"]),
                          fmt(x["L"]["S"][0]),fmt(x["L"]["E"][0]),
                          *[span(*x[k]["S"]) for k in "QA"]])
            beta.append([*key,*[span(*x[k]["S"]) for k in "UFKP"]])
    emit("release-mass","llll"+"r"*8,[
        r"Gr. & Panel & Size & Path & Groups & $\sum J$ & No $t$ & Net & $S$ & $E$ & Pooled & By group \\"],
        alpha,INPUTS,5.8)
    emit("release-sharp","llllrrrr",[
        r"Gr. & Panel & Size & Path & Separate & Any & Count & B and O \\"],beta,INPUTS,7.8)
    write("alignment-tables",LOCATORS)


if __name__=="__main__":
    assert __debug__
    main()