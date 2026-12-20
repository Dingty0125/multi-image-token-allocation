"""Check exclusion by direction and intersection of binary switch tests across executions."""
from itertools import product
from main_tables import LOCATORS,emit
from series import load,write,same,SETS,READERS,SCHEDULES,FIELDS

RULES = ("base","joint","all")
CHALLENGES = ("base","seven","opposed","full")
LAB = {"score":"D","exact":"L","both":r"D$\cap$L"}


def counts(row):
    return str(row["n"])+"/"+str(row["pairs"])


def switch():
    orig = load("reversed-gains")
    wider = load("reversed-menus")
    table = []
    for m,grade in product(READERS,FIELDS):
        if table:
            table.append(r"\addlinespace[2pt]")
        prev = None
        for i,rule in enumerate(RULES):
            high = orig[grade]["levels"]["rktrain"+m+".n4"][rule]
            both = orig[grade]["paths"]["rktrain"+m+".fixed"][rule]
            h = high["counts"]
            b = both["counts"]
            check = ["M_only","C_only","both","neither"]
            assert sum(h[v] for v in check)==h["gain"] and h["M_only"]-h["C_only"]==h["H"]
            assert b["change"]==b["same"]+b["entry_exit"] and b["reverse"]==0
            if prev:
                assert prev[0]>=h["gain"] and prev[1]>=b["common"] and prev[2]>=b["forward"]
            prev = h["gain"],b["common"],b["forward"]
            if rule!="joint":
                key = "original."+("base" if rule=="base" else "seven")
                row = wider[m]["fixed"]["forward"][grade][key]
                assert row["observed"]["n"]==b["forward"]
                assert row["observed"]["pairs"]==both["support"]["forward"]
                assert row["forced"]["n"]==b["forward_low"] and row["possible"]["n"]==b["forward_high"]
            table.append([m+"B" if i==0 else "",LAB[grade] if i==0 else "",rule.title(),
                          h["gain"],*[h[v] for v in check],f"${h['H']:+d}$",b["common"],b["forward"],
                          both["support"]["forward"],f"$[{b['forward_low']},{b['forward_high']}]$",
                          b["change"],b["same"],b["entry_exit"]])
    emit("reversed-receipts","lcl"+"r"*13,[
        r"& & & \multicolumn{6}{c}{384 sites} & \multicolumn{4}{c}{Switches at 96 and 384} & \multicolumn{3}{c}{High minus low} \\",
        r"\cmidrule(lr){4-9}\cmidrule(lr){10-13}\cmidrule(l){14-16}",
        r"Size & Gr. & Rule & Gains & M only & C only & Both & Neither & $D$ & Common & Fwd. & Pairs & Range & Net & $S$ & $E$ \\"],
        table,["reversed-gains/{score,exact}/{levels,paths}/rktrain{3,7}.{n4,fixed}"],3.18,"footnotesize",1.04)


def menus():
    src = load("reversed-menus")
    table = []
    hits = []
    for model,total in product(READERS,SCHEDULES):
        d = src[model][total]
        if table:
            table.append(r"\addlinespace[2pt]")
        for j,grade in enumerate((*FIELDS,"both")):
            out=[model+"B" if j==0 else "",total.title() if j==0 else "",LAB[grade]]
            prev=[1488,1488]
            for level in CHALLENGES:
                name = "matched."+level
                f = d["forward"][grade][name]
                v = d["reverse"][grade][name]
                assert v["observed"]["n"]==v["forced"]["n"]==0
                if grade!="both":
                    possible = (model,total,grade)==("7","native","score") and level!="full"
                    assert v["possible"]["n"]==int(possible)
                assert 0<=f["forced"]["n"]<=f["observed"]["n"]
                if grade!="both":
                    assert f["observed"]["n"]<=f["possible"]["n"]
                current=[f[t]["n"] for t in ("observed","forced")]
                assert all(a>=b for a,b in zip(prev,current,strict=True))
                prev=current
                out.extend(counts(f[t]) for t in ("observed","forced"))
            table.append(out)
            if grade=="both" and prev[-1]:
                hits.append((model,total,*prev))
    assert hits==[("3","fixed",5,1)]
    emit("reversed-menus","llc"+"rr"*4,[
         r"& & & \multicolumn{2}{c}{Base} & \multicolumn{2}{c}{Seven} & \multicolumn{2}{c}{Opposed} & \multicolumn{2}{c}{Full}\\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}",
         r"Size & Total & Grade & Obs. & Forced & Obs. & Forced & Obs. & Forced & Obs. & Forced \\"],
         table,["reversed-menus/{3,7}/{fixed,native}/{forward,reverse}/{score,exact,both}/matched.*"],
         7.2,"footnotesize",1.04)


def paths():
    raw = load("reversed-gains")
    old = load("recovery-across")
    table = []
    for field,rule in product(FIELDS,RULES):
        d = raw[field]
        assert d["active"]==144 and len(d["paths"])==16 and len(d["levels"])==56
        row = [LAB[field] if rule=="base" else "",rule.title()]
        if table and rule=="base":
            table.append(r"\addlinespace[2pt]")
        for term in ("change","same","entry_exit"):
            pos=lower=0
            for panel,model,total in product(SETS,READERS,SCHEDULES):
                key=panel+model+"."+total
                values=d["paths"][key][rule]
                point=values[term]
                if rule=="base" and term=="change":
                    same(point,old[field]["change"]["terms"][key+".change"]["estimate"])
                stats=values["intervals"][term]
                same(point-d["critical"]*stats["sd"],stats["low"])
                pos+=point>1.e-12
                lower+=stats["low"]>1.e-12
            s=d["summary"][rule][term]
            assert pos==s["positive"] and lower==s["positive_limit"]
            row.extend([pos,lower])
        flags=sum(v[rule]["change_low"]>1.e-12 for v in d["paths"].values())
        assert flags==d["summary"][rule]["positive_under_flags"]
        table.append(row+[flags])
    emit("reversed-paths","clrrrrrrr",[
         r"& & \multicolumn{2}{c}{$\Delta H$} & \multicolumn{2}{c}{Common $S$} & \multicolumn{2}{c}{In/out $E$} & \multicolumn{1}{c}{$\Delta H$}\\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-9}",
         r"Grade & Rule & Positive & Lower & Positive & Lower & Positive & Lower & Flags \\"],
         table,["reversed-gains/{score,exact}/{summary,paths,critical}"],8.45,"footnotesize",1.05)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    switch()
    menus()
    paths()
    write("reversed-tables",LOCATORS)
    print(list(LOCATORS))

