"""Joint-layout ranking comparisons, signed counts and endpoint disclosures."""
from itertools import product
from main_tables import emit,band,fmt,LOCATORS
from series import load,write,same,FIELDS,READERS,SCHEDULES
from width_tables import MODES,TAGS,FLAGS

R=load("rank-recovery")
T=load("gain-turnover")
M=load("priority-recovery")
N=1488
RANKS=("SS","GG","RR")
TERMS=("RR","RR-SS","RR-GG")
A=["rank-recovery/{score,exact}"]
B=A+["gain-turnover/{3,7}.{SS,GG,RR}.{fixed,native}.{score,exact}"]
SEP=r"\addlinespace[2pt]"


def signed(x):
    return "$"+(format(x,"+d") if x else "0")+"$"


def span(a,b):
    assert a<=b
    return "$["+str(a)+","+str(b)+"]$"


def observed():
    levels=[];links=[]
    for f,r in product(FIELDS,READERS):
        v=R[f]
        assert len(v["terms"])==54 and v["denominator"]==N
        assert v["seed"]==261339 and v["draws"]==100000
        assert sum("adverse_low" in t for t in v["terms"].values())==30
        for rank in ("SS","GG"):
            assert v["points"][r][rank]==M[f]["primary"]["points"][r][rank]
        m=v["points"][r]["RR"]
        code=[r+"B",FLAGS[f]]
        if levels:
            levels.append(SEP);links.append(SEP)
        for key,tag in TAGS.items():
            t=m["levels"][key]
            x=[t["totals"][k] for k in "BMCO"]
            y=[t["outcomes"][k] for k in ("neither","C_only","M_only","both")]
            assert sum(y)==t["g"] and y[2]-y[1]==t["h"]
            assert x[1]-x[2]==t["overall"]
            same(t["r"],t["h"]/sum(y))
            levels.append([*code,tag,*x,t["g"],*y,signed(t["h"]),fmt(t["r"]),t["flagged"]])
        for mode,low in zip(SCHEDULES,("f1","n1"),strict=True):
            z=m["changes"][mode]
            l,h=[m["levels"][k] for k in (low,"n4")]
            assert z["shared"]+z["others"]==z["net"]==h["h"]-l["h"]
            row=[*code,MODES[mode],z["common"],z["forward"],z["reverse"],
                 *[signed(z[k]) for k in ("shared","others","net")]]
            for contrast in TERMS[1:]:
                c=v["intersections"][r][contrast+"."+mode]
                b=v["points"][r][contrast[-2:]]["changes"][mode]
                assert 0<=c["common"]<=min(z["common"],b["common"])
                assert c["shared"]+c["rest"]==c["net"]==z["net"]-b["net"]
                row.extend([c["common"],signed(c["shared"]),signed(c["rest"])])
            links.append(row)
    emit("rr-counts","lll"+"r"*12,[
        r"Size & Gr. & $K$ & B & M & C & O & Gains & None & C only & M only & Both & $D$ & $R$ & Flags \\"],
        levels,A,3.4)
    emit("rr-link","lll"+"r"*12,[
        r"\multicolumn{3}{l}{Setting} & \multicolumn{6}{c}{RR at both widths} & \multicolumn{3}{c}{RR$-$SS} & \multicolumn{3}{c}{RR$-$GG} \\",
        r"\cmidrule(lr){4-9}\cmidrule(lr){10-12}\cmidrule(l){13-15}",
        r"Size & Gr. & Path & Both & Fwd. & Rev. & $nS$ & $nE$ & Net & Four & In & Rest & Four & In & Rest \\"],
        links,A,3.8)


def contrasts():
    levels=[];delta=[];risk=[]
    for f,r in product(FIELDS,READERS):
        if levels:
            levels.append(SEP);delta.append(SEP);risk.append(SEP)
        def observed(k,key):
            arms=k.split("-")
            q=key.split(".")
            def units(arm):
                v=R[f]["points"][r][arm]
                if key in TAGS:return v["levels"][key]["h"]
                return v["changes"][q[0]][q[1] if len(q)>1 else "net"]
            return units(arms[0])-(units(arms[1]) if len(arms)==2 else 0)
        for k in TERMS:
            def term(key):
                t=R[f]["terms"][".".join((r,k,key))]
                assert t["active"] and t["numerator"]==observed(k,key)
                same(t["estimate"],t["numerator"]/N)
                if "lower" in t:
                    assert t["lower"]<=t["numerator"]<=t["upper"]
                    same(t["lower"]/N,t["adverse_low"])
                    same(t["upper"]/N,t["adverse_high"])
                return t
            code=[r+"B",FLAGS[f],k.replace("-",r"$-$")]
            levels.append([*code,*[band(term(key)) for key in TAGS]])
            for mode in SCHEDULES:
                delta.append([*code,MODES[mode],*[band(term(mode+part)) for part in ("",".shared",".others")]])
            risk.append([*code,*[span(t["lower"],t["upper"]) for t in map(term,[*TAGS,*SCHEDULES])]])
    emit("rr-level","lllrrr",[r"Size & Gr. & Rule & F1 & N1 & 4 \\"],levels,A,6.4)
    emit("rr-change","llllrrr",[r"Size & Gr. & Rule & Path & $\Delta H$ & Same & In/out \\"],
        delta,A,4.65,"small",1.0)
    emit("rr-free","lllrrrrr",[r"Size & Gr. & Rule & F1 & N1 & 4 & Fixed & Native \\"],risk,A,4.8)


def release():
    rows=[];pooled=[];groups=[]
    for f,r,k,mode in product(FIELDS,READERS,RANKS,SCHEDULES):
        if rows and k=="SS" and mode=="fixed":
            for lst in (rows,pooled,groups):lst.append(SEP)
        v=T[".".join((r,k,mode,f))]
        y=R[f]["points"][r][k]
        u=v["uncertain"]
        code=[r+"B",FLAGS[f],k,MODES[mode]]
        rec=[*code]
        l,h=v["low"],v["high"]
        for z,key in ((l,"f1" if mode=="fixed" else "n1"),(h,"n4")):
            t=y["levels"][key]
            assert (t["g"],t["h"])==(z["g"],z["h"])
            assert z["plus"]-z["minus"]==z["h"]
            rec.extend([z["g"],signed(z["h"])])
        assert v["net"]==h["h"]-l["h"]==v["shared"]+v["membership"]
        assert (v["common"],v["shared"])==tuple(y["changes"][mode][i] for i in ("common","shared"))
        margin=max(0,abs(h["h"])-l["g"],abs(l["h"])-h["g"])
        assert v["distance"]==abs(v["forced"])==margin
        assert u["distance"]==abs(u["forced"])<=v["distance"]
        assert u["released"]==u["low"]["flags"]+u["high"]["flags"]
        rec.extend([v["common"],*[signed(v[s]) for s in ("shared","membership","net","forced")],
                    u["released"],signed(u["forced"])])
        rows.append(rec)
        for layout,table in (("pool",pooled),("group",groups)):
            row=[*code]
            for stem in ["quick",*[layout+"_"+t for t in ("totals","table","totals_k","table_k")]]:
                b=v["bounds"][stem]
                a,c=b["shared"]
                assert a<=v["shared"]<=c and b["membership"]==[v["net"]-c,v["net"]-a]
                if layout=="group" and stem=="quick":
                    # Include the observed net again for direct conversion.
                    row.append(signed(v["net"]))
                else:
                    row.append(span(a,c))
            table.append(row)
    assert len(T)==24
    assert sum(x["distance"]>0 for x in T.values())==12
    assert sum(x["uncertain"]["distance"]>0 for x in T.values())==4
    emit("forced","llll"+"r"*11,[
        r"Size & Gr. & Lists & Path & $g_0$ & $D_0$ & $g_1$ & $D_1$ & $k$ & $nS$ & $nE$ & Net & Bound & Flags & Free \\"],
        rows,B,3.25)
    for layout,first,table in (("pool","Quick",pooled),("pair","Net",groups)):
        emit("limits-"+layout,"llllrrrrr",[
            r"Size & Gr. & Lists & Path & "+first+r" & Totals & Hist. & Totals, $k$ & Hist., $k$ \\"],
            table,B,4.7,"small",.953)


if __name__=="__main__":
    assert __debug__
    observed()
    contrasts()
    release()
    write("membership-tables",LOCATORS)
