"""Tables for a single two-reader onset comparison on original questions."""
from main_tables import emit, LOCATORS
from series import load,write

FORMS=(("poeval7","7B"),("poevals","Smol"))
GRADES=(("score","A"),("exact","E"))
SIGNED=("P","Q","delta")
METRICS=SIGNED+("movement","forward","reverse")
MASKS=(("first_or_cap","First"),("tie_or_cap","Any"))


def num(t):
    if t is None:return "---"
    return f"{t:.2f}" if round(t,2) else "0.00"


def pt(t):
    return "$"+num(t)+"$" if t is not None else "---"


def span(a):
    return "$["+num(a[0])+","+num(a[1])+"]$" if a[0] is not None else "---"


def emit_page(key,n,headers,rows,evidence,gap=4.1,size="footnotesize",factor=1.075,left=1):
    for row in rows:
        assert type(row) is str or len(row)==n,(key,row)
    refs=["page-onset/panels/*/"+k for k in evidence]
    emit("page-onset-"+key,"l"*left+"r"*(n-left),headers,rows,refs,gap,size,factor)


def render(info):
    assert info["labels"]==["neither","C","M","both"] and info["bootstrap"]["contrasts"]==12
    main=[];grids=[];flow=[];sets=[];bands=[];counts=[];drift=[];beyond=[]
    def split(rows):
        if rows:rows.append(r"\midrule")
    def panel(row):
        v=row["points"]
        return [pt(v[k]) for k in ("gain",)+METRICS]
    for key,label in FORMS:
        base=info["panels"][key]
        assert base["misses"]["records"]==126
        for z in (counts,bands,flow,beyond):split(z)
        for flag,tag in (("cap","Cap"),("first","Tie 1"),("tie","Tie any"),*MASKS):
            row=[label,tag]
            for k in ("all","core"):
                a=base["flags"][flag][k]
                row+=[a[t] for t in ("calls","inputs","records","components")]
                assert a["denominator"]==831*(18 if k=="all" else 6)
            counts.append(row)
        old=base["drift"]
        for k,name in (("entries","Entries"),("records","Records"),("components","Groups")):
            drift.append([label,name]+[old[t][k] for t in ("text","score","exact","length","margin","first","cap")])
        for metric,title in GRADES:
            z=base[metric]
            pts=z["points"]
            raw=z["raw"]
            desc=label+" "+title
            row=[desc,z["positive"]["records"],z["positive"]["components"],pt(pts["gain"])]
            for t in SIGNED:
                v=z["interval"][t]
                row+=[pt(v["value"]),span((v["low"],v["high"]))]
            main.append(row)
            split(grids)
            for i,kind in enumerate(("Neither","C","M","Both")):
                row=[desc if not i else "",kind]
                for w in (raw,pts):
                    x=w["matrix"][i]
                    row+=[pt(v) for v in x]+[pt(sum(x))]
                grids.append(row)
            for scope,y in (("All",z),("One way",z["stricter"])):
                v=y["points"]
                flow.append([desc,scope]+[pt(v[t]) for t in ("movement","forward","reverse","direct",
                       "residual","both_in","both_out","both_net","neither_net","delta")])
            u=z["outside"]
            beyond.append([desc]+[pt(u[k][t]) for k in ("full","other") for t in SIGNED]+
                          [pt(z["historical"][k]) for k in ("gain","Q","signed_drift")]+
                          [pt(z["per_gain"][k]) for k in ("P","Q")])
            split(sets)
            for tag,y in (("One way",z["stricter"]),("Merge",z["repeated"]["merged"]),
                          ("Drop",z["repeated"]["unique"])):
                sets.append([desc,tag,y["records"],y["components"],y["positive"]["records"]]+panel(y))
            for flag,tag in MASKS:
                item=z["flags"][flag]
                y=item["clear"]
                assert y["records"]+base["flags"][flag]["core"]["records"]==834
                sets.append([desc,tag,y["records"],y["components"],y["positive"]["records"]]+panel(y))
                bands.append([desc,tag]+[span(item["bounds"][k]) for k in METRICS])

    emit_page("primary",10,[
      r" & \multicolumn{2}{c}{Positive gain} & & \multicolumn{2}{c}{Visual prefix P} & \multicolumn{2}{c}{Question Q} & \multicolumn{2}{c}{Q minus P} \\",
      r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
      r"Panel & Rows & Groups & $G$ & $H$ & 95\% limits & $H$ & 95\% limits & $\Delta$ & 95\% limits \\"],
      main,["{score,exact}/{positive,points,interval}"],4.2,"small")
    emit_page("matrix",12,[
      r" & & \multicolumn{5}{c}{Q, integrated credit} & \multicolumn{5}{c}{Q, contributions in points} \\",
      r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
      r"Panel & P & Neither & C & M & Both & Total & Neither & C & M & Both & Total \\"],
      grids,["{score,exact}/{raw,points}/matrix"],4.6,"footnotesize",1.07,2)
    emit_page("flow",12,[
      r" & & & \multicolumn{3}{c}{Direct switches} & & \multicolumn{3}{c}{Involving both} & & \\",
      r"\cmidrule(lr){4-6}\cmidrule(lr){8-10}",
      r"Panel & Gains & Move & F & R & $2(\mathrm{F}-\mathrm{R})$ & Rest & In & Out & Net & Neither & $\Delta$ \\"],
      flow,["{score,exact}/points","{score,exact}/stricter/points"],4.4,"footnotesize",1.08,2)
    emit_page("overall",12,[
      r" & \multicolumn{3}{c}{All thresholds} & \multicolumn{3}{c}{Outside gains} & \multicolumn{3}{c}{Earlier Q and drift} & \multicolumn{2}{c}{Per gain} \\",
      r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
      r"Panel & P & Q & Diff. & P & Q & Diff. & $G$ & $H$ & Drift & P & Q \\"],
      beyond,["{score,exact}/{outside,historical,per_gain}"],4.3)
    emit_page("sets",12,[
      r" & & \multicolumn{3}{c}{Size} & \multicolumn{4}{c}{Gains and signed contributions} & \multicolumn{3}{c}{Transitions} \\",
      r"\cmidrule(lr){3-5}\cmidrule(lr){6-9}\cmidrule(lr){10-12}",
      r"Panel & Check & Rows & Groups & Gain & $G$ & $H$(P) & $H$(Q) & $\Delta$ & Move & F & R \\"],
      sets,["{score,exact}/{stricter,repeated}","{score,exact}/flags/*/clear"],4.7,"footnotesize",1.08,2)
    emit_page("bounds",8,[
      r"Panel & Free & $H$(P) & $H$(Q) & $\Delta$ & Move & F & R \\"],
      bands,["{score,exact}/flags/*/bounds"],3.3,"footnotesize",1.11,2)
    emit_page("flags",10,[
      r" & & \multicolumn{4}{c}{Both grids} & \multicolumn{4}{c}{Shared anchors and four controls} \\",
      r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
      r"Reader & Flag & Calls & Inputs & Rows & Groups & Calls & Inputs & Rows & Groups \\"],
      counts,["flags"],5.6,"footnotesize",1.08,2)
    emit_page("drift",9,[
      r"Reader & Unit & Text & ANLS & Exact & Length & Gap & Tie & Cap \\"],
      drift,["drift"],6.6,"small",1.085,2)
    write("page-onset-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    render(load("page-onset"))
    print(list(LOCATORS))
