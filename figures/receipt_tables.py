"""Joint outcomes on 186 additional receipt pairs. All displayed counts are unscaled."""
from collections import Counter
from itertools import product
from main_tables import emit,band,LOCATORS
from series import read,load,write,source,same,FIELDS,READERS,SCHEDULES
from width_tables import FLAGS,MODES,TAGS

Z = load("recovered-answers")
G = load("recovery-groups")
T = load("joint-traces")
Q = load("answer-classes")
P = load("response-totals")
K = load("matched-controls")
RUNS = {"original":"I", "repeat":"II"}
SIDE = {"fixed":"f1","native":"n1"}
STEPS = list(product(READERS,FIELDS,RUNS))
DATA = ["recovery-groups/{score,exact}/partitions","recovered-answers/{3,7}/{score,exact}/{fixed,native}"]
GAP = r"\addlinespace[2pt]"


def interval(t):
    assert t["min"]<=t["observed"]<=t["max"]
    return "$["+str(t["min"])+","+str(t["max"])+"]$"


def net(v):
    return "$"+(format(v,"+d") if v else "0")+"$"


def setkey(r,f,a):
    return [r+"B",FLAGS[f],RUNS[a]]


def level(r,f,a,t,what):
    x=G[f]["terms"][".".join([r,a,t,what])]
    same(x["mean"],x["net"]/1488)
    return band(dict(x,estimate=x["mean"]))


def matrices():
    rows=[]
    traced=[]
    for r,f,a in STEPS:
        if a=="original" and rows:rows.append(GAP)
        for mode in SCHEDULES:
            v=G[f]["partitions"][r+"."+a][mode]
            x=Z[r][f][mode]["original" if a=="original" else "repeat_any"]
            w=x["events"]
            mat=v["matrix"]
            assert sum(map(sum,mat))==v["common"]==w["both_gain"]["observed"]
            assert mat[1][2]==w["g.forward"]["observed"] and mat[2][1]==w["g.backward"]["observed"]
            assert v["strict"]==2*(mat[1][2]-mat[2][1])
            assert v["shared"]==v["strict"]+v["adjacent"]
            assert v["net"]==v["shared"]+v["leaving"]+v["entering"]
            rows.append([*setkey(r,f,a),MODES[mode],v["common"],
                *["/".join(map(str,z)) for z in mat],w["g.forward"]["pairs"],
                *[net(v[k]) for k in ("shared","leaving","entering","net")]])
            if a=="original":
                j=T[r][f+"."+mode]
                b=Q[r][f+"."+mode]
                assert all(y.items()<=b["endpoints"][k].items() for k,y in j["clear_identical"].items())
                combo=[j[k] for k in ("both","clear","clear_same","clear_identical")]+[b[k] for k in ("paired","correct","two","replay")]
                tail=K["rows"][r][f]["2"]["forced"]["switches"][mode]
                assert all(z["backward"]["n"]==0 for z in combo)
                for d in ("double","forward","backward"):
                    assert tail["two_"+d]["n"]==combo[-1][d]["n"]
                    if f=="score":
                        assert P[r]["switches"][mode]["two_amounts"][d]["n"]==tail["two_amounts_"+d]["n"]
                combo.append({k:tail["two_amounts_"+k] for k in ("double","forward")})
                traced.append([r+"B",FLAGS[f],MODES[mode],
                    *[str(z["forward"]["n"])+"/"+str(z["double"]["n"]) for z in combo]])
    emit("transitions","llllr"+"r"*4+"r"+"r"*4,[
        r"& & & & & \multicolumn{4}{c}{Low state, each with four high counts} & & \multicolumn{4}{c}{Signed change in count} \\",
        r"\cmidrule(lr){6-9}\cmidrule(l){11-14}",
        r"Size & Gr. & Run & Path & Both & Neither & C only & M only & Both win & Pairs & Shared & Exit & Entry & Total \\"],
        rows,DATA,3.4,"small",1.0)
    emit("trace-classes","lll"+"r"*9,[
        r"Size & Gr. & Path & Joint & Clear & Within & Across & Aligned & Right & Two & IDs & Amounts \\"],
        traced,["joint-traces","answer-classes","matched-controls/rows/{3,7}/{score,exact}/2/forced","response-totals"],4.4)


def selected(older,later,t):
    counts=Counter()
    for p,q in zip(older["examples"],later["examples"],strict=True):
        assert all(p[k]==q[k] for k in ("group","slot","prompt","display","annotated"))
        d=p["slot"]
        for delta,name in zip((0,1+d,3+d,5+d),"BMCO",strict=True):
            label=t+"."+("B" if name=="B" else name+"14."+str(d))
            i=7*older["rates"].index(t)+delta
            j=later["columns"].index(label)
            k=later["overlap"].index(label)
            for key in ("cap","tie"):
                counts["I."+key]+=p[key][i]
                counts["II."+key]+=q[key][j]
            assert q["any_tie"][j]>=q["tie"][j]
            counts["II.any"]+=q["any_tie"][j]
            counts["I.free"]+=int(p["cap"][i] or p["tie"][i])
            counts["II.free"]+=int(q["cap"][j] or q["any_tie"][j])
            for grade in FIELDS:
                assert q["drift"][grade][k]==int(p[grade][i]!=q[grade][j])
            for grade in ("string",*FIELDS):
                counts[grade]+=q["drift"][grade][k]
            counts["calls"]+=1
    assert counts["calls"]==5952
    return counts


def warnings():
    rows=[]; drift=[]; shift=[]
    for r in READERS:
        older,later=source("rktrain"+r),read("strength/skytrain"+r)
        for t in TAGS:
            x=selected(older,later,t)
            drift.append([r+"B",TAGS[t],*[x[k] for k in ("I.cap","I.tie","I.free","II.cap","II.tie","II.any","II.free","string","score","exact")]])
    for r,f,a in STEPS:
        if rows:rows.append(GAP)
        for t in TAGS:
            g=Z[r][f]["native" if t=="n1" else "fixed"]
            raw="original" if a=="original" else "repeat_first"
            use="original" if a=="original" else "repeat_any"
            w="384" if t=="n4" else "96"
            u=g[use]["endpoints"][w]
            y=u["strata"]
            h=y["gain"]
            d=g[use]["events"][w+".net"]
            assert d["observed"]==h["net"]==G[f]["terms"][r+"."+a+"."+t+".gains"]["net"]
            assert sum(q["n"] for q in y.values())==1488
            rows.append([*setkey(r,f,a),TAGS[t],net(u["net"]),y["loss"]["n"],h["n"],h["pairs"],
                         *[h["pattern"][name] for name in ("neither","only_C","only_M","both")],net(h["net"]),
                         interval(g[raw]["events"][w+".net"]),interval(d) if use!=raw else "---"])
        for mode in SCHEDULES:
            y=Z[r][f][mode][use]
            z=y["events"]
            row=[*setkey(r,f,a),MODES[mode],y["flagged_rows"]]
            for name in ("both_gain","g.forward","g.backward","g.net"):
                d=z[name]
                assert d["min"]<=d["observed"]<=d["max"]
                row.extend([d["observed"],interval(d)])
            shift.append(row)
    emit("layout-grade","llll"+"r"*11,[
         r"Size & Gr. & Run & $K$ & All & Loss & Gain & Pairs & None & C & M & Both & $D$ & First & Any \\"],
         rows,DATA+["recovery-groups/{score,exact}/terms"],3.75,"small",1.01)
    emit("layout-drift","ll"+"r"*10,[
         r"& & \multicolumn{3}{c}{I} & \multicolumn{4}{c}{II} & \multicolumn{3}{c}{Changes} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-9}\cmidrule(l){10-12}",
         r"Size & $K$ & Cap & First & Either & Cap & First & Any & Either & Text & D & L \\"],
         drift,["receipts/rktrain{3,7}","strength/skytrain{3,7}"],5.25)
    emit("layout-ranges","llllr"+"rr"*4,[
         r"Size & Gr. & Run & Path & Flag & Both & Range & Fwd. & Range & Rev. & Range & Net & Range \\"],
         shift,DATA,4.25,"small",1.0)

def families():
    levels=[]; changes=[]
    for r,f,a in STEPS:
        if levels:levels.append(GAP)
        for t in TAGS:
            vals=[level(r,f,a,t,w) for w in ("all","gains","alternative","remaining")]
            levels.append([*setkey(r,f,a),TAGS[t],*vals])
        for path,t in SIDE.items():
            vals=[level(r,f,a,t,w) for w in ("change_all","change_gains","switch")]
            changes.append([*setkey(r,f,a),MODES[path],*vals])
    for f in FIELDS:assert len(G[f]["terms"])==72
    src=["recovery-groups/{score,exact}/terms"]
    emit("receipt-levels","llllrrrr",[
         r"Size & Gr. & Run & $K$ & Overall $A$ & On gains $H$ & Other total & Remainder \\"],
         levels,src,2.6,"small",1.025)
    emit("receipt-changes","llllrrr",[
         r"Size & Gr. & Run & Path & $\Delta A$ & $\Delta H$ & Net switches \\"],
         changes,src,5.1,"small",1.035)


def menus():
    rows=[]
    for r,f,path in product(READERS,FIELDS,SCHEDULES):
        if rows:rows.append(GAP)
        for n,how in product(("2","3","9"),("observed","forced")):
            y=K["rows"][r][f][n][how]["switches"][path]
            assert all(w["n"]==w["pairs"]==0 for k,w in y.items() if "backward" in k)
            def count(k):
                return str(y[k]["n"])+"/"+str(y[k]["pairs"])
            keys=["double","forward","best_forward","matched_double","matched_forward","two_forward","two_amounts_forward"]
            rows.append([r+"B",FLAGS[f],MODES[path],n,how.title(),*[count(k) for k in keys]])
    emit("opponents","lllrl"+"r"*7,[
         r"& & & & & \multicolumn{3}{c}{Repeat only} & \multicolumn{4}{c}{Also in original} \\",
         r"\cmidrule(lr){6-8}\cmidrule(l){9-12}",
         r"Size & Gr. & Path & Set & Rule & Both & Fwd. & Best & Both & Fwd. & Two & Amounts \\"],
         rows,["matched-controls/rows/{3,7}/{score,exact}/{2,3,9}/{observed,forced}/switches"],4.95,"small",1.0)

    case=K["example"]
    assert [(r,p,t,i) for r in READERS for p in SCHEDULES for t in ("forward","backward")
            for i in case["views"][r][p][t]["rows"]]==[("3","fixed","forward",1257)]
    out=read("switches/selected-answers")
    ans=out["answers"]
    assert out["token_classes"]==ans and out["row"]==1257 and read("strength/skytrain3")["examples"][1257]["slot"]==1
    assert len(ans)==36 and set(ans)=={0,1,2} and out["marks"]==[2 if x==0 else 1 for x in ans]
    assert ans[:2]==ans[18:20]==[0,1]
    rows=[]
    for step,start in [(96,0),(384,18)]:
        for fam,delta in [("M",2),("C",10)]:
            u=case["sets"][str(step)+fam]
            v=[ans[start],*ans[start+delta:start+delta+8]]
            assert v==u["sequence"]
            rows.append([step,fam,*v,u["numeric"],u["exact"]])
    emit("menu-answers","rl"+"r"*11,[
         r"$K$ & Family & B & Pick & $10_0$ & $10_1$ & $12_0$ & $12_1$ & $14_0$ & $15_0$ & $15_1$ & D & L \\"],
         rows,["matched-controls/example/sets","switches/selected-answers"],4.25)


if __name__=="__main__":
    assert __debug__
    matrices()
    warnings()
    families()
    menus()
    write("receipt-tables",LOCATORS)
