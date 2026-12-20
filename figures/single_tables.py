"""Single-width controls, ordinary decoding and charged two-page readings."""
from collections import defaultdict
from statistics import fmean
from series import load,read,write,same
from main_tables import emit,pt,band,fmt,LOCATORS


PANELS={"mheval3":"Photo 3","mheval7":"Photo 7","mceval3":"Test 3","mceval7":"Test 7",
        "mppeval3":"Page 3","mppeval7":"Page 7","mppevals":"Page S"}
GRADES={"primary":"D","exact":"L"}
Z=load("seven-panels")
DIRECT=load("ordinary-panels")
GAP=r"\addlinespace[3pt]"
BASIC=["seven-panels","ordinary-panels","grids/{mheval,mceval,mppeval}*"]


def limits(row,d=2):
    if "sim_lo" not in row:
        assert row["se"]<=1e-12
        return fmt(row["est"],d)
    return band(dict(low=row["sim_lo"],high=row["sim_hi"],estimate=row["est"]),d)


def uniform(groups,what):
    return fmean(fmean(what(x) for x in subset) for subset in groups.values())


def original():
    cols=[]; gains=[]; ordinary=[]; own=[]; later=[]; price=[]; legal=[]
    for grade,symbol in GRADES.items():
        key="score" if grade=="primary" else "exact"
        fam=Z if grade=="primary" else Z["exact"]
        alt=DIRECT[grade]
        assert len(alt["simultaneous"])==184 and len(fam["simultaneous"])==68
        assert alt["draws"]==fam["draws"]==10000
        if grade=="exact":
            for rows in [cols,gains,ordinary,own,later]:rows.append(GAP)
        for name,label in PANELS.items():
            u=alt["summary"][name]
            m=u["means"]
            a=u["visual_appearances"]
            v=read("grids/"+name)
            g=defaultdict(list)
            b=read("ordinary/"+name)
            assert len(b["examples"])==len(v["examples"])==u["n"]
            misses=0
            for x,y in zip(v["examples"],b["examples"],strict=True):
                d=x["slot"]
                misses+=int(d!=x["annotated"])
                assert x["group"]==y["group"] and d==y["slot"]
                g[x["group"]].append((x,y))
            assert len(g)==u["groups"]
            for k in ("B","M","C","O","plainB","plainO","hard","equal","full"):
                same(uniform(g,lambda z:z[1]["scores"][k][int(key=="exact")]),m[k])
            out=[label,symbol]
            if grade=="primary":
                price.append([label,u["groups"],u["n"],misses,a["preview_reader"].upper(),
                              a["preview"],a["reader"],a["equal"],a["total"]])
            def gap(s,table=fam):
                t=table["scores"][name+"."+s]
                if s=="interaction":
                    val=m["O"]-m["M"]-m["C"]+m["B"]
                elif s=="gain_drift":
                    val=m["O"]-m["B"]-m["plainO"]+m["plainB"]
                else:
                    i,j=s.split("-")
                    val=m[i]-m[j]
                same(t["est"],val)
                return limits(t)
            cols.append([*out,*[pt(m[i]) for i in "BMCO"],*[gap(k) for k in ("O-B","M-C","interaction")]])
            gains.append([*out,*[gap(k) for k in ("M-B","C-B","O-M","O-C")]])
            sides=("plainB","plainO","hard","equal","full")
            ordinary.append([*out,*[pt(m[i]) for i in sides],*[gap(k,alt) for k in ("plainO-plainB","hard-equal")]])
            own.append([*out,*[gap(k,alt) for k in ("plainO-hard","plainO-equal","plainO-full")]])
            changes=lambda k:sum(j[k] for j in u["by_anchor"].values())
            later.append([*out,3*u["n"],changes("strings"),changes("grades"),
                          *[gap(k,alt) for k in ("B-plainB","O-plainO","gain_drift")]])
            if grade=="primary" and name.startswith("mpp"):
                h=load(name+"-joint-menu")
                assert len(h["simultaneous"])==20
                z=h["scores"]
                def wmax(row):
                    values=row[0]["score"]
                    return max(values[j] for j in (3,4,5,11,12))
                same(z["Wmax"]["est"],uniform(g,wmax))
                for k in ("O","C","E","Equal"):
                    same(m["equal" if k=="Equal" else k],z[k]["est"])
                    same(z[k+"-Wmax"]["est"],z[k]["est"]-z["Wmax"]["est"])
                legal.append([label,pt(z["Wmax"]["est"]),pt(z["E"]["est"]),
                              *[limits(z[k+"-Wmax"]) for k in ("C","O","E","Equal")]])
    emit("single-price","lrrrrrrrr",[
         r"Panel & Groups & Requests & Misses & Previewer & Preview & Reader & Wider & Full \\"],price,BASIC,4.6)
    emit("single-mean","ll"+"r"*7,[
         r"Panel & Gr. & B & M & C & O & O $-$ B & M $-$ C & Interaction \\"],cols,BASIC,3.4)
    emit("single-gaps","llrrrr",[
         r"Panel & Gr. & M $-$ B & C $-$ B & O $-$ M & O $-$ C \\"],gains,BASIC,4.5)
    emit("single-plain","llrrrrrrr",[
         r"Panel & Gr. & B$'$ & O$'$ & Hard & Wider & Full & O$'$ $-$ B$'$ & Hard $-$ Wider \\"],ordinary,BASIC,4.8,"small",1.)
    emit("single-cost","llrrr",[
         r"Panel & Gr. & O$'$ $-$ Hard & O$'$ $-$ Wider & O$'$ $-$ Full \\"],own,BASIC,7.2,"small",1.)
    emit("single-drift","llrrrrrr",[
         r"Panel & Gr. & Calls & Text & Grade & B $-$ B$'$ & O $-$ O$'$ & Gain change \\"],later,BASIC,4.4,"small",1.)
    emit("single-max","lrrrrrr",[
         r"Panel & $W^*$ & E & C $-W^*$ & O $-W^*$ & E $-W^*$ & Wider $-W^*$ \\"],legal,
         BASIC+["mppeval{3,7,s}-joint-menu"],2.8)


def onset():
    rows=[]
    for name in list(PANELS)[:4]:
        v=load(name+"-scores")
        assert len(v["simultaneous"])==12
        z=v["scores"]
        x=read("grids/"+name)["examples"]
        def arm(k,e):
            q=e[k][:9]
            if e["slot"]:q=q[::-1]
            return q[5]-q[7]
        late=fmean(arm("score",i) for i in x)
        early=fmean(arm("whole_prefix",i) for i in x)
        same(late,z["M-C"]["est"]);same(early,z["p.M-C"]["est"])
        same(late-early,z["versus_all"]["est"])
        rows.append([PANELS[name],limits(z["M-C"]),fmt(early),limits(z["versus_all"])])
    emit("single-onset","lrrr",[
         r"Panel & Question onward & Full prefix & Difference \\"],rows,
         ["{mheval,mceval}{3,7}-scores","grids/{mheval,mceval}{3,7}"],7.3)


def milliseconds(z):
    if "sim_lo" not in z:
        assert z["se"]<1e-12
        return f'{z["est"]:.2f}'
    return "$%.2f\\ [%.2f,%.2f]$"%(z["est"],z["sim_lo"],z["sim_hi"])


def elapsed():
    t=load("ptdev3-scores")
    assert t["groups"]==32 and t["calls"]==9*4*32
    rows=[];gaps=[]
    for k,z in t["mean"].items():
        same(z["four_ms"],z["first_ms"]+z["decode"])
        rows.append([k,int(z["reader"]),int(z["preview"]),
           *[f"{z[s]:.2f}" for s in ("vision","selection","prefill","first_ms","four_ms","kv_mib","peak_added_mib")]])
    p=t["joint"]
    assert len(p["simultaneous"])==24
    for k in [k.split(".")[1] for k in p["simultaneous"] if k.startswith("first_ms.")]:
        a,b=k.split("-")
        g=[k.replace("-",r" $-$ ")]
        for var in ("first_ms","four_ms","peak_added_mib"):
            avg=t["mean"][a][var]-t["mean"][b][var]
            v=p["scores"][var+"."+k]
            same(avg,v["est"])
            g.append(milliseconds(v))
        gaps.append(g)
    src=["ptdev3-scores/mean","ptdev3-scores/joint"]
    emit("single-budget","l"+"r"*9,[
         r"Path & Reader & Preview & Vision & Selection & Prefill & First & Four & KV & Peak \\"],rows,src,4.1)
    emit("single-time","lrrr",[
         r"Comparison & First logits (ms) & Four decisions (ms) & Added peak (MiB) \\"],gaps,src,6.3)


if __name__=="__main__":
    assert __debug__
    original()
    onset()
    elapsed()
    write("single-tables",LOCATORS)
