"""Tabulate whole items on both polarities, in one or both orders."""
from main_tables import emit,LOCATORS
from page_onset_tables import span
from series import load,write


def render(data):
    counts=[];moves=[];bands=[]
    for k,name,n in (("fmseen7","Familiar",544),("fmnew7","Single",314)):
        if counts:
            for tab in (counts,moves,bands):tab.append(r"\midrule")
        for key,order,items in (("display","One",n),("both","Both",n//2)):
            x=data[k][key]
            for layout,tag in (("primary","Main"),("exchange","Swap")):
                y=x[layout]
                assert y["items"]==items
                label=[name,order,tag]
                counts.append(label+[items]+[y["successes"][i] for i in ("B","O","MP","CP","MQ","CQ")]+
                              [y["counts"]["gain"]]+[y["recovered"][i] for i in ("MP","CP","MQ","CQ")])
                moves.append(label+[y["counts"]["gain"],y["gain_pairs"],y["all_failed"],
                              y["movement"],y["forward"],y["reverse"]]+[y["counts"][i] for i in ("P","Q","delta")])
            b=x["primary"]
            u=x["membership"]
            assert u["retained"]+u["lost"]==b["counts"]["gain"]
            assert u["retained"]+u["added"]==x["exchange"]["counts"]["gain"]
            bands.append([name,order,b["marked"]]+[span(b["bounds"][i]) for i in ("gain","P","Q","delta")]+
                         [u[t] for t in ("retained","lost","added","other")])
    for seq,n in ((counts,15),(moves,12),(bands,11)):
        for row in seq:assert type(row) is str or len(row)==n
    def table(tag,n,headers,values,where,gap):
        emit("photo-complements-"+tag,"ll"+("l" if tag!="flags" else "")+"r"*n,headers,
             values,["photo-complements/*/*/"+w for w in where.split()],gap,"footnotesize",1.1)
    table("counts",12,[
        r" & & & & \multicolumn{6}{c}{Successes on all items} & & \multicolumn{4}{c}{Successes on gains} \\",
        r"\cmidrule(lr){5-10}\cmidrule(lr){12-15}",
        r"Photos & Orders & Run & Items & B & O & M$_P$ & C$_P$ & M$_Q$ & C$_Q$ & Gains & M$_P$ & C$_P$ & M$_Q$ & C$_Q$ \\"],
        counts,"primary exchange",4.05)
    table("moves",9,[
        r" & & & \multicolumn{3}{c}{Gains} & \multicolumn{3}{c}{Movement} & \multicolumn{3}{c}{Signed counts} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
        r"Photos & Orders & Run & Items & Pairs & No B & Moved & F & R & P & Q & Q$-$P \\"],
        moves,"primary exchange",5.25)
    table("flags",9,[
        r" & & & \multicolumn{4}{c}{Allowing grade changes in Main} & \multicolumn{4}{c}{Main to Swap} \\",
        r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
        r"Photos & Orders & Marked & Gains & P & Q & Q$-$P & Kept & Lost & Added & Other \\"],
        bands,"primary/bounds primary/marked membership",4.2)
    write("photo-complements-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    render(load("photo-complements"))
    print(list(LOCATORS))
