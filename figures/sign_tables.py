"""Check both grading rules and display each setting only once."""
from collections import Counter
from width_tables import R, LEVELS, SERIES, label, distinct, span, FIELDS, same
from main_tables import LOCATORS,emit,pt
from series import load,write,source,grades

def check():
    z=load("overall-recovery")
    seen={f:set() for f in FIELDS}
    robust={f:set() for f in FIELDS}
    rows=[]
    stress=[]
    requests=0
    flags=0
    for p,r in R:
        if rows:
            rows.append(r"\addlinespace[2pt]")
        for j,(a,b) in enumerate(zip(*(distinct(f,p+r) for f in FIELDS),strict=True)):
            assert a["tag"]==b["tag"]
            run=a["tag"].upper() if j<6 else "4"
            name=p+r+"."+a["tag"]
            x=[z[f]["records"][name] for f in FIELDS]
            assert x[0]["flags"]==x[1]["flags"]
            requests+=x[0]["requests"]*4
            flags+=x[0]["flags"]
            row=[*label(p,r,j==0,True),run,x[0]["flags"]]
            adverse=[*label(p,r,True,True),run]
            for f,t,u in zip(FIELDS,x,(a,b),strict=True):
                n=SERIES["units"][p]
                assert (t["groups"],t["requests"])==(n["groups"],n["records"])
                overall=u["M"]-u["C"]
                h=u["on_gains"]
                same(t["net_O_B"],u["O"]-u["B"])
                assert t["net_O_B"]>0 and abs(h)>1.e-10 and abs(overall)>1.e-10
                bad=(overall>0>h)
                assert bad==(t["direction"]=="M_to_C") and not overall<0<h
                if bad:seen[f].add(name)
                strong=t["all"]["flag_min"]>1.e-13 and t["gain"]["flag_max"]< -1.e-13
                assert strong==t["preserved"]
                if strong:robust[f].add(name)
                assert not t["separated"] and not (t["all"]["low"]>0>t["gain"]["high"])
                row.append(r"$\ast$" if strong else (r"$\circ$" if bad else ""))
                for term,y in zip(("all","gain","rest"),(overall,h,overall-h),strict=True):
                    v=t[term]
                    same(v["estimate"],y)
                    for s,k in [(-1,"low"),(1,"high")]:
                        same(v[k],y+s*z[f]["critical"]*v["sd"])
                    row.append(span(v["low"],v["high"]))
                    if term!="rest":
                        adverse.append(span(v["flag_min"],v["flag_max"]))
            if any(name in v for v in seen.values()):
                stress.append(adverse)
            rows.append(row)
    assert flags==4048 and requests==207088 and len(stress)==13
    assert seen["score"]&seen["exact"]==set(z["overlap"]["both"])
    assert len(robust["score"]&robust["exact"])==7
    for f in FIELDS:
        assert len(seen[f])==z[f]["summary"]["directions"]["M_to_C"]
        assert len(robust[f])==z[f]["summary"]["preserved"]==9
        assert len(z[f]["records"])==56 and z[f]["active"]==168
        print(f,len(seen[f]),len(robust[f]))
    x=source("rktrain7")
    members=[]
    for f in FIELDS:
        members.append({i for i,(_, (b,m,c,o)) in enumerate(grades(x,f,"n4")) if o>b})
    print("7B at 384, gains on one grade and intersection",list(map(len,members)),len(set.intersection(*members)))
    assert [*map(len,members),len(set.intersection(*members))]==[183,178,93]
    emit("width-signs","llcrcrrrcrrr",[
        r"& & & & \multicolumn{4}{c}{Default} & \multicolumn{4}{c}{Literal} \\",
        r"Panel & Size & Run & Flags & Mark & $A$ & $H$ & $U$ & Mark & $A$ & $H$ & $U$ \\"],
        rows,["overall-recovery/{score,exact}/records","series/series"],1.52,"footnotesize",.985)
    emit("width-flags","llcrrrr",[
        r"& & & \multicolumn{2}{c}{Default} & \multicolumn{2}{c}{Literal} \\",
        r"Panel & Size & Run & $A$ & $H$ & $A$ & $H$ \\"],
        stress,["overall-recovery/{score,exact}/records"],11.2,"footnotesize",1.03)
    write("sign-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions.")
    check()
