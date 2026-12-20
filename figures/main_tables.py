"""Generate the four body displays and the rows used to verify them."""
from itertools import product
from series import load,write,same,SETS,READERS,SCHEDULES,HERE

TABLES = HERE/"tables"
NAMES = {"kheval":"Photos","kceval":"Test receipts","kdeval":"Documents","rktrain":"Train receipts"}
LOCATORS = {}


def pt(x,d=2,signed=False):
    # No signed zeros at display precision.
    v = x * 100.
    if not round(v,d):
        v = 0.
    sign = "+" if signed and v>0 else ""
    return sign+f"{v:.{d}f}"


def fmt(x,d=2,signed=False):
    return "$"+pt(x,d,signed)+"$"


def band(t,d=2,signed=False):
    assert t["low"]<=t["estimate"]<=t["high"]
    return "$"+pt(t["estimate"],d,signed)+r"\ [\mkern1mu"+pt(t["low"],d)+","+pt(t["high"],d)+r"\mkern1mu]$"


def paired_cells(value):
    """Keep point estimates and intervals in independent aligned columns."""
    assert value["low"]<=value["estimate"]<=value["high"]
    limits=r"$[\mkern1mu"+pt(value["low"])+","+pt(value["high"])+r"\mkern1mu]$"
    return (fmt(value["estimate"]),limits)


def paired_columns(n):
    return r"r@{\hspace{2pt}}r"*n


def emit(key, cols, headers, rows, evidence, gap=3.0, size="small", stretch=1.045):
    assert len(evidence)>0
    doc=[r"\begingroup", "\\"+size, r"\setlength{\tabcolsep}{"+str(gap)+"pt}",
         r"\renewcommand{\arraystretch}{"+str(stretch)+"}",r"\begin{tabular}{@{}"+cols+"@{}}",
         r"\toprule",*headers,r"\midrule"]
    for r in rows:
        if isinstance(r,str):
            doc.append(r)
            continue
        doc.append(" & ".join(str(s) for s in r)+r" \\")
    doc += [r"\bottomrule",r"\end{tabular}",r"\endgroup",""]
    (TABLES/(key+".tex")).write_text("\n".join(doc))
    LOCATORS[key] = dict(evidence=evidence,rows=rows)


def completions():
    raw=load("certificate")["rows"]
    rows=[]
    for i,label in enumerate(["Minimum",r"\textbf{Observed}","Maximum"]):
        x=raw[i]
        v=x["cells"]
        assert v[2]-v[1]==x["net"]
        rows.append([label,v[2],v[1],v[3],v[0],"$"+format(x["net"],"+d")+"$"])
    emit("completion","lrrrrr",
         [r"Case & M only & C only & Both & Neither & Net \\"],
         rows,["certificate/rows","success-margins/7.score.original.n4"],5.7)


def switches():
    raw=load("recovered-answers")
    parts=load("recovery-groups")["score"]["partitions"]
    rows=[]
    for model,mode in product(READERS,SCHEDULES):
        z=raw[model]["score"][mode]
        row=[model+"B",mode.title()]
        for k,s in [("original","original"),("repeat_any","repeat")]:
            t=z[k]["events"]
            den=t["both_gain"]["observed"]
            f=t["g.forward"]
            b=t["g.backward"]["observed"]
            mat=parts[model+"."+s][mode]["matrix"]
            assert mat[1][2]==f["observed"] and mat[2][1]==b and sum(map(sum,mat))==den
            row.extend([str(f["observed"])+"/"+str(den),b,f["pairs"]])
        rows.append(row)
    emit("switch","llrrrrrr",[
         r"& & \multicolumn{3}{c}{Original} & \multicolumn{3}{c}{Repeat}\\",
         r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
         r"Size & Total & F/All & Rev. & Pairs & F/All & Rev. & Pairs \\"],
         rows,["recovered-answers/{3,7}/score/{fixed,native}/{original,repeat_any}/events",
               "recovery-groups/score/partitions"],4.0)


def width_change():
    raw=load("recovery-across")["score"]
    rows=[]
    for dataset in SETS:
        for size in READERS:
            row=[NAMES[dataset] if size==READERS[0] else "",size+"B"]
            for total in SCHEDULES:
                k=dataset+size+"."+total+"."
                c=raw["change"]["terms"][k+"change"]
                w=raw["components"]["terms"][k+"shared"]["estimate"]
                e=raw["components"]["terms"][k+"composition"]["estimate"]
                same(e+w,c["estimate"])
                row.extend([*paired_cells(c),fmt(w),fmt(e)])
            rows.append(row)
        if dataset!=SETS[-1]:
            rows.append(r"\addlinespace[2pt]")
    emit("changes","ll"+(paired_columns(1)+"rr")*2,[
         r"& & \multicolumn{4}{c}{Fixed total ($T=N$)} & \multicolumn{4}{c}{Native total ($T=K$)}\\",
         r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
         r"Panel & Size & $\Delta H$ & 95\% limits & Same & In/out & $\Delta H$ & 95\% limits & Same & In/out \\"],
         rows,["recovery-across/score/{change,components}/terms"],8.0)


def priority():
    z=load("priority-recovery")["score"]
    rows=[]
    for model,mode in product(READERS,SCHEDULES):
        d=z["parts"]["terms"][f"{model}.{mode}.swap.net"]
        a,b=[z["primary"]["terms"][f"{model}.{t}.{mode}"]["estimate"] for t in ("SG","GS")]
        same(a-b,d["estimate"])
        rows.append([model+"B",mode.title(),fmt(a),fmt(b),*paired_cells(d)])
    emit("assignment","llrr"+paired_columns(1),[
         r"Size & Total & SG & GS & SG$-$GS & 95\% limits \\"],
         rows,["priority-recovery/score/{primary,parts}/terms"],5.0)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without optimization.")
    TABLES.mkdir(exist_ok=True)
    completions()
    switches()
    width_change()
    priority()
    write("main-tables",LOCATORS)
    print(list(LOCATORS))
