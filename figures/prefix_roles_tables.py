"""Display the complete simultaneous family, query-role cells and drift checks."""
from main_tables import LOCATORS,emit
from series import load,write
from page_onset_tables import pt,span

PANELS=(("qrseen7","Familiar"),("qrnew7","Single"))
MODES=("P","V","D","Q")
TERMS=MODES+("Q-V","D-P","Q-D","V-P")


def numbers(v):
    return "$["+str(v[0])+","+str(v[1])+"]$"


def section(key,cols,head,rows,fields,gap,size="small"):
    assert all(isinstance(r,str) or len(r)==len(cols) for r in rows)
    paths=["prefix-roles/panels/*/"+k for k in fields.split()]
    emit("role-"+key,cols,head,rows,paths,gap,size,1.10)


def contrasts(data):
    rows=[]
    for t in TERMS:
        if t==TERMS[4]:rows.append(r"\midrule")
        row=["$"+t+"$"]
        for key,_ in PANELS:
            out=data[key]
            a=out["primary"]
            n=a["records"]
            v=out["interval"][t]
            x=a["totals"][t]
            assert abs(v["value"]-100*x/n)<1e-12
            if t in MODES:
                m,c=(a["recovered"][u+t] for u in ("M","C"))
                assert m-c==x
                row.extend([m,c])
            else:
                assert x==a["totals"][t[0]]-a["totals"][t[2]]
                row.extend(["---","---"])
            row.extend(["$"+str(x)+"$",pt(v["value"]),span([v["low"],v["high"]])])
        rows.append(row)
    section("contrast","l"+"rrrrr"*2,
        [r" & \multicolumn{5}{c}{Familiar} & \multicolumn{5}{c}{Single} \\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
         r"Term & M & C & Net & Points & 95\% limits & M & C & Net & Points & 95\% limits \\"],
        rows,"primary/recovered primary/totals primary/records interval",5.0)


def ranges(data):
    rows=[]
    for tag in ("gain",)+TERMS:
        if tag in ("P","Q-V"):rows.append(r"\midrule")
        row=["Gains" if tag=="gain" else "$"+tag+"$"]
        for key,_ in PANELS:
            out=data[key]
            for field in ("primary","exchange"):
                a=out[field]
                lo,hi=a["flagged"]["ranges"][tag]
                assert lo<=a["totals"][tag]<=hi
                row.append(numbers((lo,hi)))
        rows.append(row)
    section("free","lrrrr",
            [r" & \multicolumn{2}{c}{Familiar} & \multicolumn{2}{c}{Single} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Term & First & Swap & First & Swap \\"],
            rows,"primary/flagged exchange/flagged",2.45,"footnotesize")


def cells(data):
    rows=[]
    for k,label in PANELS:
        for s,name in (("primary","First"),("exchange","Swap")):
            x=data[k][s]
            d=x["changes"]
            z=x["stable"]
            same=z["total"]
            diff=sum(d.values())
            gain=x["totals"]["gain"]
            assert gain==same+diff==sum(x["joint"].values())
            rows.append([label,name,gain,diff,d["visual"],d["other"],d["rest"],
                         same,z["V"],z["D"],z["either"]])
    section("cells","ll"+"r"*9,
        [r" & & & \multicolumn{4}{c}{Different P and Q cells} & \multicolumn{4}{c}{Same P and Q cell} \\",
         r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
         r"Panel & Order & Gains & Total & $\mathrm{V{=}P,D{=}Q}$ & $\mathrm{V{=}Q,D{=}P}$ & Rest & Total & V & D & Either \\"],
        rows,"primary/joint primary/changes primary/stable exchange/joint exchange/changes exchange/stable",4.5)


def drift(data):
    keys=("first_logits","margin","gaps","first","tie","tokens","generated","capped","pred","score")
    rows=[]
    for k,label in PANELS:
        for s,name in (("repeat","Swap"),("history","Earlier")):
            x=data[k][s]
            g=x["gains"]
            assert x["checked"]==data[k]["primary"]["records"]*(22 if s=="repeat" else 14)
            rows.append([label,name,x["checked"],*[x["different"][j] for j in keys],
                         g["kept"],g["lost"],g["added"]])
    section("drift","ll"+"r"*14,
        [r" & & & \multicolumn{10}{c}{Entries that differ} & \multicolumn{3}{c}{Gains} \\",
         r"\cmidrule(lr){4-13}\cmidrule(lr){14-16}",
         r"Panel & Other & Total & Logits & Gap & All & First & Tie & IDs & Len & Cap & Text & Grade & Kept & Lost & New \\"],
        rows,"history repeat",2.6,"footnotesize")


def render(obj):
    assert tuple(obj["terms"])==TERMS and obj["cells"]==["neither","C","M","both"]
    for method in (contrasts,ranges,cells,drift):method(obj["panels"])


if __name__=="__main__":
    render(load("prefix-roles"))
    write("prefix-roles-tables",LOCATORS)
