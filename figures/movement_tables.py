"""Compare linked movement and what survives removal of cross-start links."""
from main_tables import emit,LOCATORS
from page_onset_tables import pt,span
from series import load,write


SETS=(
    ("mheval3","Old photos 3B"),("mheval7","Old photos 7B"),
    ("mceval3","Receipts 3B"),("mceval7","Receipts 7B"),
    ("poeval7","Pages 7B A"),("poevals","Pages Smol A"),
    ("poeval7-exact","Pages 7B E"),("poevals-exact","Pages Smol E"),
    ("fmseen7","Familiar 7B"),("fmnew7","Single 7B"))


def render(data):
    assert set(data)=={k for k,v in SETS}
    full=[]; restricted=[]
    for i,(k,name) in enumerate(SETS):
        if i and i%2==0:
            for x in (full,restricted):x.append(r"\midrule")
        t=data[k]
        assert set(t)=={"all","two","three"}
        s=t["all"]
        full.append([name,str(s["groups"])+"/"+str(s["total_groups"]),s["rows"],pt(s["gain"]),
            *[span(s[level][key]) for level in ("pooled","grouped") for key in ("two","four")],
            pt(s["moved"]),pt(s["percent"]["two"])])
        for n,sub in enumerate(("two","three"),2):
            y=t[sub]
            restricted.append([name if n==2 else "",n,y["groups"],y["rows"],pt(y["gain"]),
                *[span(y[level][field]) for level in ("pooled","grouped") for field in ("two","four")],
                pt(y["moved"]),pt(y["percent"]["two"])])
    for rows,n in ((full,10),(restricted,11)):
        for row in rows:
            assert type(row) is str or len(row)==n
    emit("movement-total","l"+"r"*9,[
        r" & \multicolumn{3}{c}{Positive gains} & \multicolumn{2}{c}{Pooled} & \multicolumn{2}{c}{By group} & \multicolumn{2}{c}{Linked} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        r"Panel & Groups & Rows & $G$ & Two & Four & Two & Four & Move & \% \\"
        ],full,["movement/*/all"],3.25,"footnotesize",1.11)
    emit("movement-groups","l"+"r"*10,[
        r" & & \multicolumn{3}{c}{Positive gains} & \multicolumn{2}{c}{Pooled} & \multicolumn{2}{c}{By group} & \multicolumn{2}{c}{Linked} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r"Panel & Min. & Groups & Rows & $G$ & Two & Four & Two & Four & Move & \% \\"
        ],restricted,["movement/*/two","movement/*/three"],3.3,"footnotesize",1.10)
    write("movement-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    render(load("movement"))
    print(list(LOCATORS))
