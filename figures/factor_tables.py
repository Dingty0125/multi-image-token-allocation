"""Count, prefix and suffix interventions at the same visual budget."""
from fractions import Fraction as F
from itertools import product
from main_tables import emit,LOCATORS
from series import load,write


LAYOUTS=("primary","exchange")
CODES=tuple(format(i,"03b") for i in range(8))
BITS=dict(zip(("100","010","001"),("Counts","Prefix","Suffix")))
TESTS=("100-010","001-010","100-001")
BALANCE=("000-010","001-011","100-110","101-111","001-111")
PROFILES=("PP","QQ","QP","PQ")
SCREENS={"fixed":"Both","fixed-101":"Balanced","fixed-010":"Skewed","reverse":"All four",
         "reverse-same":"Same","reverse-crossed":"Cross"}
SLICES={"all":"Full panel","majority":"Six votes","presence":"Presence","absence":"Absence",
        "correct_choice":"Preview right","wrong_choice":"Preview wrong"}


def math(x):
    return "$"+str(x)+"$"


def signed(x):
    return math(format(x,"+d") if x else "0")


def number(x,d=2):
    if x is None:return "--"
    value=float(F(x))
    return math(format(value if round(value,d) else 0.,"."+str(d)+"f"))


def pct(x,total):
    return number(F(100*x,total),1) if total else "--"


def band(t):
    lo,v,hi=t
    assert lo<=v<=hi
    return math(f"[{lo},{hi}]")


def count(x):
    return str(x["count"])+"/"+str(x["pairs"])



def directions(x):
    return [x["wins"],x["win_pairs"],x["losses"],x["loss_pairs"],signed(x["net"])]


def paired(code):
    return math(code)


def summary(a):
    d=a["support"]
    rows=[]
    for code,title in BITS.items():
        n=d["gain_"+code]["count"]
        z=d["loss_"+code]["count"]
        rows.append([title,code,format(d["all_"+code]["count"],","),n,d["exclusive_"+code]["count"],z])
    emit("factor-main","lcrrrr",
        [r"Change & Bits & All / 1,808 & Gains / 226 & Only & Lost \\"],rows,
        ["factor/layouts/*/support"],3.3,"small",1.08)


def primary(a):
    gain=a["support"]["gain"]["count"]
    rows=[]
    for term in TESTS:
        comp=a["comparisons"][term]
        diff=a["bounds"][term]
        assert comp["net"]==diff[1] and comp["n"]==gain
        p=a["limits"][term]
        rows.append([paired(term),*directions(comp),pct(comp["net"],gain),
                    *[number(p[k]) for k in ("value","se","low","high")],band(diff)])
    emit("factor-tests","l"+"r"*11,
        [r"& \multicolumn{2}{c}{Left only} & \multicolumn{2}{c}{Right only} & & & \multicolumn{4}{c}{Full panel, points} & \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){8-11}",
         r"Difference & $n$ & Pairs & $n$ & Pairs & Net & \% & Est. & SD & Low & High & Flag range \\"],rows,
        ["factor/layouts/*/comparisons","factor/layouts/*/bounds","factor/layouts/*/limits"],4.4,"small",1.08)


def readings(a):
    b,s=a["bounds"],a["support"]
    rows=[]
    for k in CODES:
        t="all_"+k
        h="gain_"+k
        f=a["flags"]
        alln=s[t]["count"]
        keep=s[h]["count"]
        rows.append([k,count(s[t]),pct(alln,a["n"]),band(b[t]),
                     count(s[h]),pct(keep,s["gain"]["count"]),band(b[h]),
                     *[f[key][k] for key in ("first","tie","cap","stopped_at_cap","by_cell")]])
    emit("factor-cells","c"+"r"*11,
        [r"& \multicolumn{3}{c}{Correct overall} & \multicolumn{3}{c}{Correct on gains} & \multicolumn{5}{c}{Decoding} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-12}",
         r"Bits & $n/p$ & \% & Range & $n/p$ & \% & Range & First & Any & Cap & Stop & Flag \\"],rows,
        ["factor/layouts/*/bounds","factor/layouts/*/support","factor/layouts/*/flags"],4.4,"small",1.075)


def slices(data,a):
    rows=[]
    for key,title in SLICES.items():
        r=a["subgroups"][key]
        prev=data["preview"].get(key)
        assert r["retained"]["111"]==r["gain"]["count"]
        if prev:
            assert (prev["total"]["count"],prev["total"]["pairs"])==(r["requests"],r["pairs"])
        else:assert key in ("correct_choice","wrong_choice")
        row=[title,str(r["requests"])+"/"+str(r["pairs"]),
             count(prev["errors"]) if prev else "--",count(prev["ties"]) if prev else "--",
             count(r["gain"]),*[r["retained"][k] for k in BITS],
             *[signed(r["ordinary"][k]["net"]) for k in PROFILES]]
        if key in ("presence","correct_choice"):rows.append(r"\midrule")
        rows.append(row)
    emit("factor-slices","l"+"r"*11,
        [r"& \multicolumn{4}{c}{Requests and pairs} & \multicolumn{3}{c}{Singles} & \multicolumn{4}{c}{Net on gains} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-12}",
         r"Subset & Total & Errors & Ties & Gains & 100 & 010 & 001 & PP & QQ & QP & PQ \\"],rows,
        ["factor/preview","factor/layouts/*/subgroups"],4.6,"small",1.09)


def joint(a):
    b,s=a["bounds"],a["support"]
    rows=[]
    for code,name in BITS.items():
        keys=["cross_"+code+"_"+str(i)+str(j) for i,j in product((0,1),repeat=2)]
        assert sum(s[k]["count"] for k in keys)==s["gain"]["count"]
        assert sum(s[k]["count"] for k in keys[2:])==s["gain_"+code]["count"]
        assert sum(s[k]["count"] for k in keys[1::2])==s["loss_"+code]["count"]
        for key in ("exclusive_","all_omissions_","loss_"):keys.append(key+code)
        rows.append([name,*[count(s[k]) for k in keys]])
        rows.append(["",*[band(b[k]) for k in keys]])
    for i,key in enumerate(("one","two","three")):
        if not i:rows.append(r"\midrule")
        rows.append(["Min. "+str(i+1),count(s[key]),band(b[key]),"","","","",""])
    emit("factor-omit","l"+"r"*7,
        [r"& \multicolumn{4}{c}{Alone succeeds, omission fails} & & & \\",
         r"\cmidrule(lr){2-5}",
         r"Change & 00 & 01 & 10 & 11 & Only & Required & Lost \\"],rows,
         ["factor/layouts/*/support","factor/layouts/*/bounds"],6.2,"small",1.075)
    rows=[]
    for i in CODES:
        z=[a["joint"][i+j] for j in CODES]
        rows.append([i,*[count(cell) for cell in z]])
        rows.append(["",*[band(b["joint_"+i+j]) for j in CODES]])
    emit("factor-grid","c"+"r"*8,[r"Pass $\backslash$ Fail & "+" & ".join(CODES)+r" \\"],rows,
        ["factor/layouts/*/joint","factor/layouts/*/bounds"],6.8,"small",1.07)


def balance(a):
    raw=a["subgroups"]["all"]
    b,s=a["bounds"],a["support"]
    rows=[]
    for key in ("all","00","01","10","11"):
        z=raw["changes"][key]
        title="All" if key=="all" else key
        pre="all_" if key=="all" else "stratum_"+key+"_"
        if key=="00":rows.append(r"\midrule")
        for j,t in enumerate(BALANCE):
            pair=z[t]
            marker=pre+t
            assert pair["net"]==b[marker][1]
            assert pair["wins"]==b[marker+"_wins"][1] and pair["losses"]==b[marker+"_losses"][1]
            rows.append([title if not j else "",
                         str(pair["n"])+"/"+str(pair["groups"]) if not j else "",
                         paired(t),*directions(pair),*[band(b[marker+k]) for k in ("_wins","_losses","")]])
        if key!="all":
            assert s["stratum_"+key]["count"]==z[BALANCE[0]]["n"]
    emit("factor-balance","lrl"+"r"*8,
        [r"& & & \multicolumn{2}{c}{Left only} & \multicolumn{2}{c}{Right only} & & \multicolumn{3}{c}{Flag ranges} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){9-11}",
         r"BO & $n/p$ & Difference & $n$ & Pairs & $n$ & Pairs & Net & Left & Right & Net \\"],rows,
         ["factor/layouts/*/subgroups/all/changes","factor/layouts/*/bounds"],5.0,"footnotesize",1.035)


def fixed(a):
    b=a["bounds"]
    profiles=a["profiles"]
    names={"ordinary":"Ordinary","QP":"Balanced","PQ":"Skewed","common":"Shared","reverse":"One way"}
    rows=[]
    for k,n in names.items():
        v=profiles["membership"][k]
        vals=[count(v[t]) for t in ("total","kept","lost","added")]
        marker={"QP":"balanced","PQ":"skewed","common":"common","ordinary":"gain"}.get(k)
        if marker:
            assert b[marker][1]==v["total"]["count"]
            vals.append(band(b[marker]))
        else:vals.append("--")
        if k in ("QP","PQ","common"):
            vals.extend([band(b[k+"_"+t]) for t in ("kept","lost","added")])
        else:vals+=["--"]*3
        rows.append([n,*vals])
    emit("factor-sets","l"+"r"*8,
        [r"& \multicolumn{4}{c}{Requests and pairs} & \multicolumn{4}{c}{Flag ranges in requests} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Gains & Total & Kept & Lost & Added & Total & Kept & Lost & Added \\"],rows,
         ["factor/layouts/*/profiles/membership","factor/layouts/*/bounds"],4.2,"small",1.09)
    rows=[]
    for k,n in names.items():
        for j,t in enumerate(PROFILES):
            v=profiles["dense"][k][t]
            term="profile_"+k+"_"+t
            rows.append([n if not j else "",t,*directions(v),*([band(b[term+h]) for h in ("_wins","_losses","")]
                        if k!="reverse" else ["--"]*3)])
    emit("factor-profiles","lc"+"r"*8,
        [r"& & \multicolumn{2}{c}{M only} & \multicolumn{2}{c}{C only} & & \multicolumn{3}{c}{Flag ranges} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){8-10}",
         r"Gains & Pair & $n$ & Pairs & $n$ & Pairs & Net & M only & C only & Net \\"],rows,
        ["factor/layouts/*/profiles/dense","factor/layouts/*/bounds"],6.8,"small",1.05)


def screens(a,t):
    rows=[]
    for label,name in SCREENS.items():
        w=a["profiles"]["screen"][label]
        p=t["screen"][label]
        assert w["queried"]==p["queried"] and p["rows"]==a["n"]
        assert set(w["points"])==set(p["points"])
        eligible=w["eligible"]
        for key,v in w["points"].items():
            assert F(p["points"][key])==F(v["num"],v["den"])
            base=key if label.startswith("fixed") else "reverse"
            assert F(p["points"][key])*a["n"]==100*a["profiles"]["dense"][base][key]["net"]
        if label=="reverse":rows.append(r"\midrule")
        rows.append(["Fixed" if label.startswith("fixed") else "Reverse",name,w["naive"],eligible,
                     w["queried"],w["distinct_requests"],pct(w["queried"],eligible),
                     *[number(p["points"][key]) if key in p["points"] else "--" for key in PROFILES]])
    emit("factor-screen","ll"+"r"*9,
        [r"& & \multicolumn{5}{c}{Extra grades} & \multicolumn{4}{c}{Signed differences, points} \\",
         r"\cmidrule(lr){3-7}\cmidrule(lr){8-11}",
         r"Task & Target & All & Eligible & Read & Unique & \% & PP & QQ & QP & PQ \\"],rows,
        ["factor/layouts/*/profiles/screen","factor-contrasts/text/*/screen"],5.3,"small",1.08)


def marginal(panels):
    labels={"familiar":"Familiar","single":"Single","text":"Text",
            "7B-ANLS":"Pages 7B A","Smol-ANLS":"Pages Smol A",
            "7B-exact":"Pages 7B E","Smol-exact":"Pages Smol E"}
    pairs={"S-K":r"$s-r$","S-J":r"$s-j$","K-J":r"$r-j$"}
    rows=[]
    assert set(panels)==set(labels)
    for panel,name in labels.items():
        data=panels[panel]
        x=data["primary"]
        if "exchange" in data:assert x==data["exchange"]
        if panel in ("text","7B-ANLS","7B-exact"):rows.append(r"\midrule")
        for j,tag in enumerate(pairs if x["complete"] else ("S-K",)):
            row=[name if not j else "",pairs[tag]]
            for part in ("corrections","overall"):
                y=x[part]
                d=y.get("signed_counts",y)["contrasts"][tag]
                assert F(d["alone"])+F(d["removal"])==2*F(d["uniform"])
                for key in ("alone","removal","uniform"):
                    row.append(number(d[key],(1 if key=="uniform" else 0) if "signed_counts" in y else 3))
            rows.append(row)
    emit("factor-margins","lc"+"r"*6,
        [r"& & \multicolumn{3}{c}{On ordinary gains} & \multicolumn{3}{c}{Overall} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Panel & Pair & Alone & Removal & Mean & Alone & Removal & Mean \\"],rows,
         ["factor-contrasts/*/*/corrections","factor-contrasts/*/*/overall"],4.9,"small",1.11)


def individual(a,t):
    rows=[]
    for pop,title in (("corrections","On gains"),("overall","Overall")):
        cnt=t[pop]["signed_counts"]
        v=cnt["uniform_marginals"]
        group=a["subgroups"]["all"]
        values=group["total" if pop=="overall" else "retained"]
        total=values["111"]-values["000"]
        assert sum(map(F,v.values()))==total
        rows.append([title,*[number(v[k],2) for k in "KJS"],signed(total)])
    emit("factor-effects","lrrrr",
        [r"Target & Counts & Prefix & Suffix & Total \\"],rows,
        ["factor-contrasts/text/*","factor/layouts/*/subgroups/all"],4.8,"small",1.10)


def costs(a,panels):
    sources=load("factor-cost")
    older=load("anchor-profiles")["panels"]
    names={"familiar":("Familiar","fmseen7"),"single":("Single","fmnew7"),
           "7B-ANLS":("Pages 7B","poeval7"),"Smol-ANLS":("Pages Smol","poevals"),
           "text":("Text",None)}
    rows=[]
    assert set(sources)==set(names)
    for name,(title,key) in names.items():
        runs=sources[name]
        z=runs["primary"]
        if "exchange" in runs:assert z==runs["exchange"]
        n=z["requests"]
        assert z["marginals"]==2*z["singles"]==2*z["removals"]
        assert z["all"]==2*n and z["combined"]==z["marginals"]+z["fixed"]-z["overlap"]
        assert z["combined"]==z["outside"]+z["marginals"] and z["unique"]<=n
        if key:
            assert n==older[key]["requests"] and z["fixed"]==older[key]["fixed"]["required"]
            assert n==older[key]["one_way"]["records"] and "replay" not in z
        else:
            full=panels[name]["primary"]
            assert z["fixed"]==a["profiles"]["screen"]["fixed"]["queried"]
            assert z["singles"]==a["support"]["gain"]["count"]
            w=z["replay"]["combined"]
            for label,col in zip("KJS",BITS):
                assert F(w["singles"][label])*n==100*a["support"]["gain_"+col]["count"]
                assert F(w["removals"][label])*n==100*a["support"]["loss_"+col]["count"]
            assert w["fixed_points"]==full["screen"]["fixed"]["points"]
            assert all(v==full["corrections"][k] for k,v in w["corrections"].items())
        assert sum(z["outside_by_cell"].values())==z["outside"]
        rows.append([title,n,*[z[k] for k in ("singles","marginals","fixed","overlap")],
                     str(z["outside_by_cell"]["101"])+"/"+str(z["outside_by_cell"]["010"]),
                     *[z[k] for k in ("combined","unique","all")],
                     pct(z["combined"],2*n)])
    emit("factor-cost","l"+"r"*10,
         [r"Panel & $n$ & Single & Orders & Fixed & Shared & Extra & Union & Rows & $2n$ & \% \\"],
         rows,["factor-cost/*/*","factor-contrasts/text/*/corrections","factor/layouts/*/support",
               "anchor-profiles/panels/*/fixed","anchor-profiles/panels/*/one_way"],4.5,"small",1.09)


def generate():
    data=load("factor")
    panels=load("factor-contrasts")
    a,r=[data["layouts"][k] for k in LAYOUTS]
    # Pool no data. One display covers both executions only on exact equality.
    assert a==r and data["decision"]["grade_agreement"] and data["decision"]["membership_agreement"]
    for fn in (summary,primary,readings,joint,balance,fixed):fn(a)
    slices(data,a)
    marginal(panels)
    costs(a,panels)
    for fn in (screens,individual):fn(a,panels["text"]["primary"])
    write("factor-tables",LOCATORS)


if __name__=="__main__":
    generate()
