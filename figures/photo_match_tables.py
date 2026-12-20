"""Compute the matched-photo tables and the common overview from linked records."""
from main_tables import emit,LOCATORS
from series import load,write
from page_onset_tables import pt,span

KEYS=(("fmseen7","Familiar"),("fmnew7","Single"))
SCORE=("P","Q","delta")
ARMS=("B","O","MP","CP","MQ","CQ")
CONTRASTS=("MP","CP","MQ","CQ")


def signed(n):
    return ("$"+f"{n:+d}"+"$") if n else "0"


def interval(t):
    return span((t["low"],t["high"]))


def item(key,cols,head,rows,fields,gap=3.7,size="footnotesize",height=1.085):
    for z in rows:
        assert isinstance(z,str) or len(z)==len(cols),(key,z)
    paths=["photo-match/panels/*/"+k for k in fields.split()]
    emit("photo-match-"+key,cols,head,rows,paths,gap,size,height)


def main_display(info,old,pages):
    """Movement and gain are both expressed over every request or component."""
    v=old["panels"]["mheval7"]
    n=v["requests"]
    earlier=v["default"]
    rows=[["Earlier",pt(100*earlier["gains"]/n),pt(100*earlier["changed"]/n),
           pt(earlier["H_full"]["point"]),pt(earlier["H_question"]["point"]),
           pt(earlier["delta_H"]["point"]),interval(earlier["delta_H"])],r"\midrule"]
    for key,name in KEYS:
        x=info["panels"][key]
        y=x["primary"]
        assert x["interval"]["delta"]["value"]==y["points"]["delta"]
        rows.append([name,pt(100*y["gain"]/y["records"]),pt(100*y["movement"]/y["records"]),
                     *[pt(y["points"][t]) for t in SCORE],interval(x["interval"]["delta"])])
    rows.append(r"\midrule")
    for key,name in (("poeval7","Doc. 7B"),("poevals","Doc. Smol")):
        x=pages["panels"][key]["score"]
        y=x["points"]
        rows.append([name,*[pt(y[t]) for t in ("gain","movement",*SCORE)],interval(x["interval"]["delta"])])
    emit("photo-match-main","lrrrrrr",
        [r"Panel & $G$ & Move & $H_{\mathrm{P}}$ & $H_{\mathrm{Q}}$ & $\Delta$ & 95\% for $\Delta$ \\"],rows,
        ["onset-history/panels/mheval7/default","photo-match/panels/*/primary",
         "photo-match/panels/*/interval","page-onset/panels/*/score/{points,interval}"],
        2.5,"footnotesize",1.105)


def render(info):
    assert info["labels"]==["neither","C","M","both"] and info["bootstrap"]["contrasts"]==6
    assert tuple(info["arms"])==ARMS
    main_display(info,load("onset-history"),load("page-onset"))
    primary=[];counts=[];mass=[];matrix=[];display=[];bounds=[];cutoffs=[];order=[];preview=[];eligibility=[]
    def split(rows):
        if rows:rows.append(r"\midrule")
    for key,name in KEYS:
        x=info["panels"][key]
        y=x["primary"]
        n=y["records"]
        assert x["exchange"]["scope"]=="all"
        for table in (counts,matrix,mass,display,bounds,cutoffs,order,eligibility):split(table)
        row=[name,y["pairs"],n,y["gain_pairs"],y["gain"]]
        for k in SCORE:
            v=x["interval"][k]
            row.extend([pt(v["value"]),interval(v)])
        primary.append(row)
        def successes(tag,z):
            counts.append([name,tag]+[z["success"][t] for t in ARMS]+
                          [z["gain"]]+[z["recovered"][t] for t in CONTRASTS])
        successes("Main",y)
        successes("Exchange",x["exchange"]["repeat"])
        if key=="fmseen7":
            h=x["previous"]
            successes("Earlier",h["previous"])
        p=x["preview"]
        for mode,tag in (("locked","Main"),("fresh","Fresh")):
            v=p[mode]
            w=y if mode=="locked" else p["rescored"]
            preview.append([name,tag,v["second"],v["ties"],v["misses"],*v["wrong_by_display"],
                            w["gain"],*[signed(w["counts"][k]) for k in SCORE]])
        def member(tag,v,s):
            assert v["added"]+v["retained"]==s["gain"]
            eligibility.append([name,tag,*[v[k] for k in ("retained","lost","added","other")]])
        member("Main to exchange",x["exchange"]["membership"],x["exchange"]["repeat"])
        member("Main to fresh",p["membership"],p["rescored"])
        if key=="fmseen7":member("Earlier to main",h["membership"],y)
        for i,state in enumerate(("Neither","C","M","Both")):
            r=y["matrix"][i]
            matrix.append([name if not i else "",state,*r,sum(r)])
        for tag,z in (("All",y),("One way",x["exclude_opposite"])):
            mass.append([name,tag,z["gain"],z["movement"],z["moving_pairs"],z["forward"],z["reverse"],
                         signed(z["direct"]),z["other_moves"],signed(z["residual"]),
                         *[signed(z["counts"][t]) for t in SCORE]])
        def subset(tag,v):
            display.append([name,tag,v["pairs"],v["records"],v["gain"],v["movement"],
                            *[signed(v["counts"][t]) for t in SCORE],
                            *[signed(v["ordinary"][t]) for t in SCORE]])
        subset("All",y)
        for field,items in (("display",["Original","Reversed"]),("layout",["P first","Q first"]),
                            ("negative",["Positive","Negative"]),("miss",["Hit","Miss"])):
            for label,v in zip(items,x[field],strict=True):subset(label,v)
        if "unique_base" in x:subset("Unique",x["unique_base"])
        subset("Exchange",x["exchange"]["repeat"])
        for field,tag in (("first","First"),("tie","Any")):
            v=x["flags"][field]
            bounds.append([name,tag,v["calls"],v["requests"],v["pairs"],
                           *[span(v["bounds"][t]) for t in ("gain",*SCORE)]])
        for v in x["votes"]:
            u=v["graded"]
            r=v["membership"]
            assert r["retained"]+r["lost"]==y["gain"] and r["retained"]+r["added"]==u["gain"]
            cutoffs.append([name,v["minimum"],u["gain"],r["retained"],r["lost"],r["added"],
                       *[signed(u["counts"][t]) for t in SCORE],
                       *[span(v["bounds"][t]) for t in SCORE]])
        for field,tag in (("exchange","Swap"),("previous","Earlier")):
            if field not in x:continue
            w=x[field]
            for selector,label,num in (("flags","All",18),("nonunit","Nonunit",12),("selected","Selected",6)):
                order.append([name,tag,label,num*n,*[w[selector].get(t,"---") for t in
                     ("pred","generated","capped","margin","first","score","tokens","gaps","tie","first_logits")]])
    item("primary","lrrrrrrrrrr",[
        r" & \multicolumn{2}{c}{Panel} & \multicolumn{2}{c}{Gains} & \multicolumn{2}{c}{Visual prefix} & \multicolumn{2}{c}{Question} & \multicolumn{2}{c}{Change} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r"Photos & Pairs & Rows & Pairs & Rows & $H_{\mathrm{P}}$ & 95\% limits & $H_{\mathrm{Q}}$ & 95\% limits & $\Delta$ & 95\% limits \\"],
        primary,"primary interval",4.0,"small")
    item("counts","ll"+"r"*11,[
        r" & & \multicolumn{6}{c}{Successes on all requests} & & \multicolumn{4}{c}{Successes on gains} \\",
        r"\cmidrule(lr){3-8}\cmidrule(lr){10-13}",
        r"Photos & Reading & B & O & M$_{\mathrm{P}}$ & C$_{\mathrm{P}}$ & M$_{\mathrm{Q}}$ & C$_{\mathrm{Q}}$ & Gains & M$_{\mathrm{P}}$ & C$_{\mathrm{P}}$ & M$_{\mathrm{Q}}$ & C$_{\mathrm{Q}}$ \\"],
        counts,"primary exchange/repeat previous/previous",4.6,"small")
    item("matrix","llrrrrr",[
        r" & & \multicolumn{4}{c}{At Q} & \\",
        r"\cmidrule(lr){3-6}",
        r"Photos & At P & Neither & C & M & Both & Total \\"],
        matrix,"primary/matrix",3.1,"footnotesize",1.105)
    item("flow","ll"+"r"*11,[
        r" & & & \multicolumn{2}{c}{Moves} & \multicolumn{3}{c}{Direct} & \multicolumn{2}{c}{Other} & \multicolumn{3}{c}{Signed counts} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}\cmidrule(lr){11-13}",
        r"Photos & Rule & Gains & Rows & Pairs & F & R & Net & Rows & Net & P & Q & Q$-$P \\"],
        mass,"primary exclude_opposite",5.0,"small")
    item("display","ll"+"r"*10,[
        r" & & \multicolumn{4}{c}{Coverage} & \multicolumn{3}{c}{On gains} & \multicolumn{3}{c}{Overall} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
        r"Photos & Subset & Pairs & Rows & Gains & Move & P & Q & Q$-$P & P & Q & Q$-$P \\"],
        display,"primary display layout negative miss unique_base exchange/repeat",5.6)
    item("flags","llrrrrrrr",[
        r" & & \multicolumn{3}{c}{Affected} & \multicolumn{4}{c}{Permitted totals} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-9}",
        r"Photos & Flags & Calls & Rows & Pairs & Gains & P & Q & Q$-$P \\"],
        bounds,"flags",6.4,"small")
    item("votes","l"+"r"*11,[
        r" & & & \multicolumn{3}{c}{Gains} & \multicolumn{3}{c}{Signed counts} & \multicolumn{3}{c}{Free any flags} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
        r"Photos & $k$ & Total & Kept & Lost & Added & P & Q & Q$-$P & P & Q & Q$-$P \\"],
        cutoffs,"votes",4.35,"footnotesize",1.075)
    item("execution","lll"+"r"*11,[
        r" & & & & \multicolumn{6}{c}{Common fields} & \multicolumn{4}{c}{Paired execution only} \\",
        r"\cmidrule(lr){5-10}\cmidrule(lr){11-14}",
        r"Photos & Versus & Set & Calls & Text & Len. & Cap & Gap & Tie & Grade & IDs & Gaps & Any & Logits \\"],
        order,"exchange previous",3.9)
    item("preview","ll"+"r"*9,[
        r" & & & & \multicolumn{3}{c}{Wrong selections} & & \multicolumn{3}{c}{Signed counts} \\",
        r"\cmidrule(lr){5-7}\cmidrule(lr){9-11}",
        r"Photos & Scores & Second & Ties & Total & Orig. & Rev. & Gains & P & Q & Q$-$P \\"],
        preview,"preview primary",5.2,"small")
    item("members","llrrrr",[
        r"Photos & Comparison & Kept & Lost & Added & Other \\"],
        eligibility,"exchange previous preview",5.2,"small")
    write("photo-match-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    render(load("photo-match"))
    print(list(LOCATORS))
