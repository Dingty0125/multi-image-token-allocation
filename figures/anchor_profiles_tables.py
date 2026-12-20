"""Active grade queries, whole-panel envelopes, completions and reverse-score replays."""
from math import isclose
from main_tables import emit,LOCATORS
from series import load,write

LABELS={"fmseen7":"Familiar 18","fmnew7":"Single 18","familiar-PQ":"Familiar 22",
        "single-PQ":"Single 22","mheval3":"Old photos 3B","mheval7":"Old photos 7B",
        "mceval3":"Receipts 3B","mceval7":"Receipts 7B",
        "poeval7":"Pages 7B A","poevals":"Pages Smol A",
        "poeval7-exact":"Pages 7B E","poevals-exact":"Pages Smol E"}
CORE={"fmseen7":"Familiar","fmnew7":"Single","poeval7":"Pages 7B","poevals":"Pages Smol"}


def number(x,d=2):
    return "$"+format(x if round(x,d) else 0.,"."+str(d)+"f")+"$"


def fraction(x,n):
    return number(100*x/n,1)


def net(t):
    return "$("+",".join((f"{v:+d}" if v else "0") for v in t)+")$"


def pair(t):
    return "$("+",".join(map(str,t))+")$"


def summary(panels):
    rows=[]
    for key,name in CORE.items():
        d=panels[key]
        a=d["fixed"]
        n=d["requests"]
        pp=a["profiles"]
        r=d["one_way"]["plans"]["reverse"]["records"]
        assert a["budget"]==2*n and pp["QP"]["required"]+pp["PQ"]["required"]==a["required"]
        rows.append([name,n,a["required"],fraction(a["required"],2*n),r,fraction(r,n)])
    emit("anchor-main","lrrrrr",
         [r" & & \multicolumn{2}{c}{Fixed} & \multicolumn{2}{c}{Reverse} \\",
          r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
          r"Sample & $n$ & Grades & \% & Grades & \% \\"],rows,
         ["anchor-profiles/panels/*/fixed/required","anchor-profiles/panels/*/one_way/plans/reverse/records"],
         3.7,"footnotesize",1.08)


def missing(panels):
    original=load("prefix-balance")["panels"]
    rows=[]
    for i,(key,name) in enumerate(LABELS.items()):
        d=panels[key]
        if i in (2,4,6,8,10):rows.append(r"\midrule")
        f=d["fixed"]
        n=d["requests"]
        prior=original[key]
        assert prior["requests"]==n and isclose(prior["gain"],f["gain"],abs_tol=1e-10)
        for j,c in enumerate(("QP","PQ")):
            v=f["profiles"][c]
            score=prior["crossed"][("second","first")[j]]
            assert isclose(v["fixed_input_H"],score,abs_tol=1e-10)
            assert v["read"]==("101","010")[j]
            row=[name if not j else "",n if not j else "",c,v["read"],v["required"],
                 v["for_either_total"],v["for_gain"],number(v["low"]),number(v["high"]),
                 number(v["fixed_input_H"]),number(v["additional_M"]),number(v["additional_C"])]
            ratio=v["sufficient_retention_ratio"]
            rows.append(row+[number(ratio*100,2) if ratio is not None else "--",
                             f["touched"] if not j else ""])
    emit("anchor-missing","lrcc"+"r"*10,
        [r"& & & & \multicolumn{3}{c}{Grade requests} & \multicolumn{2}{c}{Range} & \multicolumn{4}{c}{Original corrections and additions} & \\",
         r"\cmidrule(lr){5-7}\cmidrule(lr){8-9}\cmidrule(lr){10-13}",
         r"Panel & $n$ & Pair & Read & $H$ & Both & $G$ & Low & High & $D$ & $A^+$ & $A^-$ & $100\tau$ & Union \\"],
         rows,["anchor-profiles/panels/*/fixed","prefix-balance/panels/*/crossed"],3.4,"footnotesize",1.10)


def witnesses(panels):
    rows=[]
    for k,name in (("fmseen7","Familiar"),("fmnew7","Single")):
        if rows:rows.append(r"\midrule")
        w=panels[k]["witnesses"]
        for kind in ("add","drop"):
            a,b=[w[kind+"_"+end] for end in ("tied","favor_M")]
            assert all(a[x]==b[x] for x in ("correct","gains","common","modified"))
            assert a["net"]==w["net"] and min(b["net"])>0
            rows.append([name if kind=="add" else "",kind.capitalize(),a["modified"],a["common"],
                         pair(a["correct"]),pair(a["gains"]),net(a["net"]),net(b["net"])])
    emit("anchor-cases","llrrrrrr",
         [r"Panel & Change & Affected & Shared & Correct $101,010$ & Gains & Completion I & Completion II \\"],
         rows,["anchor-profiles/panels/fm*/witnesses"],4.9,"small",1.08)


def validation(panels):
    photos=load("photo-match")["panels"]
    pages=load("page-onset")["panels"]
    rows=[]
    for k,label in LABELS.items():
        if "one_way" not in panels[k]:continue
        v=panels[k]["one_way"]
        if k in ("poeval7","poeval7-exact"):rows.append(r"\midrule")
        plain=k.split("-")[0]
        src=(photos[k]["exclude_opposite"] if k in photos else
             pages[plain]["exact" if k.endswith("-exact") else "score"]["stricter"])
        a,b,c=[v["plans"][m] for m in ("reverse-same","reverse-crossed","reverse")]
        assert a["records"]+b["records"]-v["overlap"]==c["records"]
        assert v["same_only"]+v["crossed_only"]==c["records"]-v["overlap"]
        assert c["H"]=={**a["H"],**b["H"]}
        for m in "PQ":
            assert isclose(a["H"][m*2],src["points"][m],abs_tol=1.e-10)
        rows.append([label,v["records"],a["records"],b["records"],c["records"],
                     c["inputs"],v["same_only"],v["crossed_only"],number(v["gain"]),
                     *[number(c["H"][h]) for h in ("PP","QQ","QP","PQ")]])
    emit("anchor-reverse","l"+"r"*12,
         [r"& & \multicolumn{4}{c}{Active} & \multicolumn{2}{c}{Only} & & \multicolumn{4}{c}{Signed recovery on one-way gains} \\",
          r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){10-13}",
          r"Panel & $n$ & Same & Cross & Any & Inputs & Same & Cross & $G'$ & PP & QQ & QP & PQ \\"],
          rows,["anchor-profiles/panels/*/one_way","photo-match/panels/*/exclude_opposite","page-onset/panels/*/{score,exact}/stricter"],
          3.7,"footnotesize",1.10)


if __name__=="__main__":
    estimates=load("anchor-profiles")
    samples=estimates["panels"]
    assert set(samples)==set(LABELS) and estimates["contrast_order"]==["QP","PQ"]
    for function in (summary,missing,witnesses,validation):
        function(samples)
    write("anchor-profiles-tables",LOCATORS)
