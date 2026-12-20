"""Shared predicted word. Regenerate the manuscript tables from paired report objects."""
from main_tables import emit,LOCATORS
from series import load,write
from factor_tables import number,band,math,signed,count,CODES,LAYOUTS

WORDS={"U":"Original","N":"Unknown","A":"Prediction","X":"Opposite"}
SLICES={"all":"Full","correct_choice":"Right","wrong_choice":"Wrong","ties":"Tied",
        "presence":"With","absence":"Without","display0":"Order 1","display1":"Order 2",
        "majority":"Six votes","five_vote":"Five votes"}
TERMS=("B_A-B_N","OB_A-OB_N","P_N","Q_N","D_N","P_A","Q_A","D_A","I","I_absence-I_presence")
LABELS=(r"B change",r"O $-$ B change",r"PP, N",r"QQ, N",r"$D_{\rm N}$",
        r"PP, A",r"QQ, A",r"$D_{\rm A}$",r"$I$",r"$I_{\rm without}-I_{\rm with}$")
PROFILES=("PP","QQ","QP","PQ")
SINGLES=("100-010","001-010","100-001")
REMOVED=("100","010","001")
SRC="hint/layouts/*/subgroups"


def tests(data,first,exchange):
    assert tuple(data["family"])==TERMS
    rows=[]
    for k,label in zip(TERMS,LABELS,strict=True):
        est=first["limits"][k]
        left,right=(v["bounds"][k] for v in (first,exchange))
        assert left[1]==right[1] and est["value"]==left[1]*100/data["requests"]
        x=data["decision"]["supported_signs"][k]
        sign={1:"$+$",-1:"$-$",0:"--"}[x]
        rows.append([label,signed(left[1]),*[number(est[t]) for t in ("value","se","low","high")],
                     band(left),band(right),sign])
    emit("hint-tests","lrrrrrrrc",
        [r"& & \multicolumn{4}{c}{Full panel, points} & \multicolumn{2}{c}{Flag range, units} & \\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}",
         r"Term & Units & Est. & SD & Low & High & First & Exchange & Sign \\"],rows,
         ["hint/layouts/*/limits","hint/layouts/*/bounds","hint/decision"],10.6,"small",1.1)


def answers(x):
    rows=[]
    for word,label in WORDS.items():
        t=x["texts"][word]
        both=t["overall"]
        gains=t["on_gains"]
        val=lambda k:signed(gains["contrasts"][k]["net"])
        assert gains["success"]["111"]==t["gain"]["count"]
        assert t["gain"]["count"]-t["loss"]["count"]==t["advantage"]["net"]
        rows.append([word,label,both["success"]["000"],both["success"]["111"],
             signed(t["advantage"]["net"]),count(t["gain"]),count(t["loss"]),
             *map(val,PROFILES),signed(gains["D"]["net"])])
    emit("hint-levels","cl"+"r"*10,
        [r"ID & Field & B & O & O $-$ B & Gain & Loss & PP & QQ & QP & PQ & $D$ \\"],rows,[SRC+"/all/texts"],9.0,"small",1.105)


def history(old):
    assert old["mask"]=="Q" and old["requests"]==1088
    rows=[]
    for k,desc in [("original","Original clause"),("bare","No clause"),("command","Ordinal command")]:
        v=old["cases"][k]
        rows.append([desc,*[v["all"][c] for c in "BMCO"],v["gains"],v["losses"],
                     v["M"],v["C"],signed(v["net"])])
    emit("hint-command","l"+"r"*9,
        [r"& \multicolumn{4}{c}{All} & & & \multicolumn{3}{c}{On gains} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){8-10}",
         r"User text & B & M & C & O & Gains & Losses & M & C & M $-$ C \\"],rows,
        ["hint-history/cases"],12.3,"small",1.09)


def turnover(x):
    d=x["turnover"]
    assert d["order"]==["00","01","10","11"]
    cells=d["N_to_A"]
    assert sum(map(sum,cells))==x["requests"]
    rows=[[code,*row,sum(row)] for code,row in zip(d["order"],cells,strict=True)]
    rows.extend([r"\midrule",["All",*map(sum,zip(*cells,strict=True)),x["requests"]]])
    emit("hint-flow","lrrrrr",[r"N to A & 00 & 01 & 10 & 11 & All \\"],rows,[SRC+"/all/turnover/N_to_A"],8.55)
    rows=[]
    for k in ("retained","arrivals","departures","neither"):
        v=d["parts"][k]
        values=[]
        for word in ("N","A"):
            for term in ("P","Q","D"):
                z=v[word][term]
                values.append(signed(z["net"]) if z["mean"] is not None else "--")
        rows.append([k.capitalize(),count(v),*values,signed(v["net"]),v["contributing_pairs"],
                     number(v["mean"],3),number(v["points"])])
    emit("hint-turnover","l"+"r"*11,
        [r"& & \multicolumn{3}{c}{N} & \multicolumn{3}{c}{A} & \multicolumn{4}{c}{Contribution to $I$} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-12}",
         r"Set & Size & PP & QQ & $D$ & PP & QQ & $D$ & Units & Pairs & Mean & Points \\"],
        rows,[SRC+"/all/turnover/parts"],8.62,"small",1.085)

def shifts(groups):
    rows=[]
    for k,label in SLICES.items():
        v=groups[k]
        table=v["turnover"]
        B=v["B"]
        terms=[]
        for word in WORDS:
            z=v["texts"][word]
            terms.append(z["overall"]["success"]["000"])
        half=B["half_sum-N"]["net"]
        assert half*2==terms[2]+terms[3]-2*terms[1]
        effect=table["I"]
        rows.append([label,v["requests"],v["pairs"],*terms,
                     signed(B["A-N"]["net"]),signed(B["A-X"]["net"]),number(half,1),
                     signed(effect["net"]),number(effect["points"])])
    emit("hint-shifts","l"+"r"*11,
        [r"& & & \multicolumn{4}{c}{B correct} & \multicolumn{3}{c}{B changes} & \multicolumn{2}{c}{$I$} \\",
         r"\cmidrule(lr){4-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
         r"Slice & $n$ & Pairs & U & N & A & X & A $-$ N & A $-$ X & Half & Units & Points \\"],
        rows,[SRC+"/*/B",SRC+"/*/turnover"],8.4,"small",1.08)


def panel(groups,grade):
    rows=[];effects=[];profiles=[]
    for k,label in SLICES.items():
        if rows:
            for block in (rows,effects,profiles):block.append(r"\midrule")
        for word in WORDS:
            z=groups[k]["texts"][word]
            s=z[grade]
            prefix=[label if word=="U" else "",word]
            values=[str(s["success"][c])+"/"+str(s["success_pairs"][c]) for c in CODES]
            n=str(s["requests"])+"/"+str(s["pairs"])
            rows.append(prefix+[n,*values])
            tests=s["contrasts"]
            compare=tests["101-111"]
            effects.append(prefix+[s["requests"],*[signed(tests[c]["net"]) for c in (*PROFILES,*SINGLES)],
                                    signed(compare["net"]),signed(s["D"]["net"])])
            if grade=="on_gains":
                loss=z["loss"]
                profiles.append(prefix+[count(z["gain"]),count(loss),
                    *[count(s["removal_losses"][c]) for c in REMOVED],
                    compare["wins"],compare["losses"],
                    z["overall"]["contrasts"]["101-111"]["wins"],z["overall"]["contrasts"]["101-111"]["losses"]])
    where=[SRC+"/*/texts/*/"+grade]
    title="all" if grade=="overall" else "gains"
    emit("hint-"+title,"lc"+"r"*9,
         ["Slice & ID & Size & "+" & ".join(CODES)+r" \\"],rows,where,7.0,"small",1.06)
    emit("hint-net-"+title,"lc"+"r"*10,
         [r"& & & \multicolumn{4}{c}{M $-$ C} & \multicolumn{3}{c}{Single differences} & & \\",
          r"\cmidrule(lr){4-7}\cmidrule(lr){8-10}",
          r"Slice & ID & $n$ & PP & QQ & QP & PQ & $k-p$ & $s-p$ & $k-s$ & 101 $-$ O & $D$ \\"],
         effects,where,8.4,"small",1.055)
    if grade=="on_gains":
        emit("hint-losses","lc"+"r"*9,
             [r"& & & & \multicolumn{3}{c}{O succeeds, omission fails on gains} & \multicolumn{2}{c}{Gains} & \multicolumn{2}{c}{All} \\",
              r"\cmidrule(lr){5-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
              r"Slice & ID & Gain & Loss & Counts & Prefix & Suffix & 101 & O & 101 & O \\"],
             profiles,[SRC+"/*/texts"],8.55,"small",1.05)


def markers(a,r):
    rows=[]
    for label,z in (("First",a),("Exchange",r)):
        if rows:rows.append(r"\midrule")
        for word in WORDS:
            p=z["flags"][word]
            raw=p["all_rows"]
            flags=[sum(p["by_cell"][tag].values()) for tag in ("first","tie","cap","stopped_at_cap","marked")]
            assert flags[-1]==p["count"]
            counts=band(z["bounds"]["gain_"+word]) if word in ("A","N") else "--"
            rows.append([label if word=="U" else "",word,raw["tie"],raw["cap"],*flags,count(p["touched"]),
                         count(p["gain_touched"]),counts])
    emit("hint-flags","lc"+"r"*10,
        [r"& & \multicolumn{2}{c}{All 18} & \multicolumn{5}{c}{Selected eight} & \multicolumn{2}{c}{Touched} & \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-9}\cmidrule(lr){10-11}",
         r"Layout & ID & Tie & Cap & First & Tie & Cap & End & Any & All & Gains & Gain range \\"],
        rows,["hint/layouts/*/flags","hint/layouts/*/bounds"],9.1,"small",1.08)


def generate():
    data=load("hint")
    a,r=[data["layouts"][k] for k in LAYOUTS]
    assert data["texts"]==list(WORDS)
    assert a["subgroups"]==r["subgroups"] and a["limits"]==r["limits"]
    assert data["decision"]["grade_agreement"] and data["decision"]["membership_agreement"]
    groups=a["subgroups"]
    assert set(groups)==set(SLICES)
    tests(data,a,r)
    markers(a,r)
    history(load("hint-history"))
    answers(groups["all"])
    turnover(groups["all"])
    shifts(groups)
    for field in ("overall","on_gains"):panel(groups,field)
    write("hint-tables",LOCATORS)


if __name__=="__main__":
    generate()
