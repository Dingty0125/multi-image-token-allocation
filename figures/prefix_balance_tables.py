"""Common-mask and equal-nominal-total comparisons from the same readings."""
from math import isclose
from main_tables import emit,LOCATORS
from series import load,write

PANEL_NAMES=(
    ("fmseen7","Familiar 18"),("fmnew7","Single 18"),
    ("familiar-PQ","Familiar 22"),("single-PQ","Single 22"),
    ("familiar-VD","Familiar 22"),("single-VD","Single 22"),
    ("mheval3","Old photos 3B"),("mheval7","Old photos 7B"),
    ("mceval3","Receipts 3B"),("mceval7","Receipts 7B"),
    ("poeval7","Pages 7B A"),("poevals","Pages Smol A"),
    ("poeval7-exact","Pages 7B E"),("poevals-exact","Pages Smol E"),
)


def signed(x):
    return "$"+format(x,"+d")+"$" if x else "$0$"


def number(x):
    return "$"+format(x if round(x,2) else 0.,".2f")+"$"


def counts(panel,*values):
    assert panel["equal_size"] and panel["binary"]
    items=[v*panel["requests"]/100 for v in values]
    assert all(isclose(round(v),v,abs_tol=1e-10) for v in items)
    return [round(v) for v in items]


def main_display(data):
    selected=load("photo-match")["panels"]
    rows=[]
    for label,masks,part,key in (
        ("Mask, gains","PP","common","first"),
        ("Mask, gains","QQ","common","second"),
        (r"$7{:}1$, gains","PQ","crossed","first"),
        (r"$1{:}1$, gains","QP","crossed","second"),
        (r"$7{:}1$, all","PQ","overall","crossed_first"),
        (r"$1{:}1$, all","QP","overall","crossed_second")):
        if masks=="PQ":rows.append(r"\midrule")
        row=[label,*masks]
        for cohort in ("fmseen7","fmnew7"):
            panel=data["panels"][cohort]
            cell=selected[cohort]["primary"]
            values=cell["success" if part=="overall" else "recovered"]
            n,=counts(panel,panel[part][key])
            assert n==values["M"+masks[0]]-values["C"+masks[1]]
            row.append(signed(n))
        rows.append(row)
    emit("prefix-pairs-main","lccrr",[r"Match, cases & M & C & Familiar & Single \\"],rows,
         ["prefix-balance/panels/fm*/common,crossed,overall",
          "photo-match/panels/fm*/primary/recovered,success"],5.5,"footnotesize",1.06)


def transitions(data):
    panels=data["panels"]
    assert set(panels)=={k for k,title in PANEL_NAMES}
    rows=[]
    for j,(key,name) in enumerate(PANEL_NAMES):
        if j in (2,4,6,10):rows.append(r"\midrule")
        d=panels[key]
        p,q=d["common"],d["crossed"]
        assert p["movement"]==q["movement"] and p["movement"]>=d["group_lower"]-1e-10
        assert p["forward"]==q["neither_to_both"] and p["reverse"]==q["both_to_neither"]
        assert q["forward"]==p["neither_to_both"] and q["reverse"]==p["both_to_neither"]
        modes="VD" if key.endswith("-VD") else "PQ"
        values=[d["gain"],d["a"],d["b"]]
        for obj in (p,q):values.extend(obj[x] for x in ("first","second","forward","reverse"))
        values.extend([d["group_lower"],p["movement"]])
        if key.startswith("poeval"):
            cells=[number(x) for x in values]
        else:
            cells=["$"+str(v)+"$" for v in counts(d,*values)]
        rows.append([name,modes,*cells])
    emit("prefix-pairs","ll"+"r"*13,
         [r" & & & & & \multicolumn{4}{c}{Same mask} & \multicolumn{4}{c}{Matched sums} & \multicolumn{2}{c}{Either} \\",
          r"\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(lr){14-15}",
          r"Panel & $XY$ & Gain & $a_M$ & $a_C$ & $XX$ & $YY$ & F & R & $XY$ & $YX$ & F & R & $L_2$ & $\Omega$ \\"],
         rows,["prefix-balance/panels/*"],2.6,"footnotesize",1.12)


def precision(data):
    obj=data["precision"]
    assert obj["draws"]==100000 and obj["order"]==95000 and obj["seed"]==261435
    by_key={(d["panel"],d["name"]):d for d in obj["rows"]}
    assert len(by_key)==len(obj["rows"])==14
    rows=[]
    for key,label in (("a","M, Q minus P"),("b","C, P minus Q"),
                      ("skewed",r"$7{:}1$, gains"),("balanced",r"$1{:}1$, gains"),
                      ("change",r"$a_M-a_C$, gains"),
                      ("overall_skewed",r"$7{:}1$, all"),("overall_balanced",r"$1{:}1$, all")):
        if key in {"skewed","overall_skewed"}:rows.append(r"\midrule")
        row=[label]
        for title,size in (("familiar",1088),("single",628)):
            z=by_key[title,key]
            lo,hi=z["range"]
            assert lo<=z["count"]<=hi and isclose(z["point"],100*z["count"]/size)
            if z["se"] is None:
                assert z["low"] is None and z["high"] is None
                band="---"
            else:
                assert z["se"]>0 and z["low"]<=z["point"]<=z["high"]
                band=f"$[{z['low']:.2f},{z['high']:.2f}]$"
            row+=[signed(z["count"]),f"$[{lo},{hi}]$",number(z["point"]),band]
        rows.append(row)
    emit("prefix-pair-limits","lrrrrrrrr",
         [r" & \multicolumn{4}{c}{Familiar} & \multicolumn{4}{c}{Single} \\",
          r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
          r"Comparison & Count & Flags & Points & 95\% limits & Count & Flags & Points & 95\% limits \\"],
         rows,["prefix-balance/precision/rows"],4.8,"small",1.1)


if __name__=="__main__":
    data=load("prefix-balance")
    main_display(data)
    transitions(data)
    precision(data)
    write("prefix-balance-tables",LOCATORS)
