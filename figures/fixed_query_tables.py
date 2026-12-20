"""Count the all-request and correction rankings in one 22-row grid."""
from main_tables import LOCATORS,emit
from series import load,write

ORDER=("P","V","D","Q")


def render(current,partition):
    assert tuple(current["terms"][:4])==tuple(partition["terms"][:4])==ORDER
    rows=[]
    for panel,label in (("qrseen7","Familiar"),("qrnew7","Single")):
        a=current["panels"][panel]
        b=partition["panels"][panel]
        assert a["primary"]==a["exchange"] and b["primary"]==b["exchange"]
        for key,title,col in (("success","all","A"),("recovered","gains","H")):
            p=a["primary"]
            count=p["records"] if key=="success" else p["totals"]["gain"]
            vals=[p[key]["M"+k]-p[key]["C"+k] for k in ORDER]
            assert all(z==b["primary"]["terms"][k][col]["count"] for k,z in zip(ORDER,vals,strict=True))
            rows.append([label+", "+title,f"{count:,}",*["$"+format(x,"+d")+"$" for x in vals]])
        if panel=="qrseen7":rows.append(r"\midrule")
    emit("fixed-query","lrrrrr",[
        r"7B photos & Cases & P & V & D & Q \\",
        r"\cmidrule(lr){3-6}",
        r"Visual queries & & On & On & Off & Off \\",
        r"Delimiters & & On & Off & On & Off \\"],rows,
         ["prefix-roles/panels/*/primary/"+k for k in ("success","recovered","records","totals")]+
         ["role-totals/panels/*/primary/terms"],3.8,"footnotesize",1.08)


if __name__=="__main__":
    render(load("prefix-roles"),load("role-totals"))
    write("fixed-query-tables",LOCATORS)
