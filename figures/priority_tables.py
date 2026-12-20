"""Priorities, gain membership under each assignment and development checks."""
from itertools import product
from series import load,write,same,READERS,FIELDS,SCHEDULES
from main_tables import band,pt,fmt,emit,LOCATORS
from width_tables import FLAGS,MODES,TAGS
from single_tables import limits

ORDERS=("SS","SG","GS","GG")
P=load("priority-recovery")
O=load("mixed-comparison")
GAP=r"\addlinespace[2pt]"
D=["priority-recovery/{score,exact}/primary"]
X=["priority-recovery/{score,exact}/parts"]
FORM=dict(SS="SS",SG="SG",GS="GS",GG="GG",predicted="Pred.",other="Other",interaction="Int.")
FORM.update({t+"-SS":t+r"$-$SS" for t in ORDERS[1:]})


def development():
    earlier=load("repeat-development")
    z=load("skysm3-control-drift")["summary"]
    assert earlier["3"]["text"]==z["strings"] and earlier["3"]["first"]==z["top_changed"]
    rows=[]
    def dev(layout,r,k,x):
        rows.append([layout,r+"B",k,x["comparisons"],f'{x["min_cosine"]:.6f}',
                     *[x[i] for i in ("first","text","length","grade","exact")]])
    dev("Repeat","3","Default",dict(earlier["3"],grade=z["primary_changed"],exact=z["exact_changed"]))
    for k,v in (("default","Default"),("matched_math","Math")):
        w=load("skysm7-dual")[k]
        t=dict(comparisons=w["controls"],min_cosine=w["minimum_cosine"],first=w["top_changed"],text=w["strings"],
               length=w["length"],grade=w["primary_changed"],exact=w["exact_changed"])
        if k=="matched_math":assert earlier["7"].items()<=t.items()
        dev("Repeat","7",v,t)
    rows.append(GAP)
    for r in READERS:
        y=load("mxsm"+r+"-scores")
        assert y["sanity"]==(r=="3")
        if r=="7":
            assert not y["registered_default_pass"] and y["matched_control_pass"]
        for k,v in (("triple","Three default"),("combined","Combined default"),
                    ("three_math","Three math"),("combined_math","Combined math")):
            if k in y:dev("Rankings",r,v,y[k])
    emit("rank-development","lll"+"r"*7,[
         r"Study & Size & Direct layout & Calls & Min.\ cosine & First & Text & Length & D & L \\"],rows,
         ["repeat-development","skysm3-control-drift","skysm7-dual","mxsm{3,7}-scores"],4.1)


def observed(f):
    points=P[f]["primary"]["points"]
    xs=[];links=[]
    for r,k in product(READERS,ORDERS):
        w=points[r][k]
        if xs:xs.append(GAP)
        for tag in TAGS:
            u=w["levels"][tag]
            counts=[u["totals"][t] for t in "BMCO"]
            both=[u["outcomes"][s] for s in ("neither","C_only","M_only","both")]
            assert sum(both)==u["g"] and both[2]-both[1]==u["h"]
            assert counts[1]-counts[2]==u["overall"]
            same(u["r"],u["h"]/u["g"])
            same(u["h"]/1488,P[f]["primary"]["terms"][r+"."+k+"."+tag]["estimate"])
            xs.append([r+"B",k,TAGS[tag],*counts,u["g"],*both,
                       fmt(u["h"]/1488),fmt(u["r"]),u["flagged"]])
        for path,low in zip(SCHEDULES,("f1","n1"),strict=True):
            a=w["changes"][path]
            assert a["net"]==a["shared"]+a["others"]==w["levels"]["n4"]["h"]-w["levels"][low]["h"]
            links.append([r+"B",k,MODES[path],a["common"],a["forward"],a["reverse"],
                           *["$"+str(a[t])+"$" for t in ("shared","others","net")],
                           w["levels"][low]["g"]-a["common"],w["levels"]["n4"]["g"]-a["common"]])
    emit("rank-counts-"+f,"lll"+"r"*12,[
         r"Size & Lists & $K$ & B & M & C & O & Gain & None & C only & M only & Both & $H$ & $R$ & Flags \\"],
         xs,D,3.6,"small",1.01)
    emit("rank-links-"+f,"lll"+"r"*8,[
         r"Size & Lists & Path & Common & Fwd. & Rev. & Shared & Other & Total & Exit & Entry \\"],
         links,D,4.7,"small",1.02)


def estimates():
    low=[];high=[]; full=[];risk=[]
    for f in FIELDS:
        a=P[f]["primary"]["terms"]
        b=P[f]["parts"]["terms"]
        assert len(a)==100 and len(b)==64
        for r in READERS:
            if low:
                low.append(GAP);high.append(GAP)
            for k in list(ORDERS)+[t+"-SS" for t in ORDERS[1:]]+["predicted","other","interaction"]:
                before=[r+"B",FLAGS[f],FORM[k]]
                row=[a[".".join([r,k,t])] for t in [*TAGS,*SCHEDULES]]
                low.append([*before,*[band(z) for z in row[:3]]])
                def adverse(z):
                    assert z["adverse_low"]<=z["estimate"]+1e-12 and z["adverse_high"]>=z["estimate"]-1e-12
                    return "$["+pt(z["adverse_low"])+","+pt(z["adverse_high"])+"]$"
                high.append([*before,*[band(z) for z in row[3:]],*[adverse(z) for z in row[3:]]])
            for path in SCHEDULES:
                if full:full.append(GAP)
                for k in [*ORDERS,"swap"]:
                    names=[".".join((r,path,k,t)) for t in ("shared","composition","ratio")]
                    s,e,ratio=[b[idx] for idx in names]
                    total=b[r+"."+path+".swap.net"] if k=="swap" else a[r+"."+k+"."+path]
                    same(total["estimate"],s["estimate"]+e["estimate"])
                    if k=="swap":
                        same(total["estimate"],a[r+".SG."+path]["estimate"]-a[r+".GS."+path]["estimate"])
                        risk.append([r+"B",FLAGS[f],MODES[path],band(total),adverse(total)])
                    full.append([r+"B",FLAGS[f],MODES[path],"Swap" if k=="swap" else k,
                                 band(s),band(e),band(ratio)])
    emit("rank-h","lllrrr",[
          r"Size & Gr. & Term & F1 & N1 & 4 \\"],low,D,6.0)
    emit("rank-delta","lllrrrr",[
          r"Size & Gr. & Term & Fixed & Native & Fixed range & Native range \\"],high,D,4.3)
    emit("rank-parts","llllrrr",[
          r"Size & Gr. & Path & Lists & Shared & Other & $\Delta R$ \\"],full,X,5.4,"small",1.)
    dual=[]
    for x,y in zip(risk[:4],risk[4:],strict=True):
        assert x[0]==y[0] and x[2]==y[2] and x[1]=="D" and y[1]=="L"
        dual.append([x[0],x[2],*x[3:],*y[3:]])
    emit("rank-swap","llrrrr",[
          r"Size & Path & D estimate & D flag range & L estimate & L flag range \\"],dual,X,4.75)


def overall():
    rows=[]
    for f,r in product(FIELDS,READERS):
        y=O[f]["source"]
        assert len(y["simultaneous"])==70
        a=y["scores"]
        if rows:rows.append(GAP)
        for k in [*ORDERS,"SG-GS"]:
            row=[FLAGS[f],r+"B",k.replace("-",r"$-$")]
            for t in ("low","high","change"):
                z=a[r+"."+k+"."+t]
                def delta(order):
                    w=P[f]["primary"]["points"][r][order]["levels"]
                    hi=w["n4"]["overall"];lo=w["f1"]["overall"]
                    return dict(low=lo,high=hi,change=hi-lo)[t]
                v=delta(k) if k in ORDERS else delta("SG")-delta("GS")
                same(z["est"],v/1488)
                row.append(limits(z))
            rows.append(row)
    emit("rank-a","lllrrr",[
        r"Gr. & Size & Lists & F1 & 4 & Change \\"],rows,D+["mixed-comparison/{score,exact}/source"],5.9)


if __name__=="__main__":
    assert __debug__
    development()
    for f in FIELDS:observed(f)
    estimates()
    overall()
    write("priority-tables",LOCATORS)
