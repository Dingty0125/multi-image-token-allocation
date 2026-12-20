"""Fixed-input signed counts on all requests, on gains, and on the complement."""
from main_tables import LOCATORS,emit
from series import load,write

TERMS=("P","V","D","Q","Q-V","D-P","Q-D","V-P")
PANELS=("qrseen7","qrnew7")
COLUMNS=("A","H","E")


def render(totals,locked):
    assert tuple(totals["terms"])==TERMS and tuple(totals["columns"])==COLUMNS
    rows=[]
    for k in TERMS:
        if k=="Q-V":rows.append(r"\midrule")
        row=["$"+k+"$"]
        for name in PANELS:
            part=totals["panels"][name]
            assert part["primary"]==part["exchange"]
            z=part["primary"]["terms"][k]
            assert z["A"]["count"]==z["H"]["count"]+z["E"]["count"]
            for field in ("primary","exchange"):
                ref=locked["panels"][name][field]
                assert part["records"]==ref["records"]
                assert z["H"]["range"]==ref["flagged"]["ranges"][k]
                assert z["H"]["count"]==ref["totals"][k]
                if k in TERMS[:4]:
                    scores=ref["success"]
                    assert z["A"]["count"]==scores["M"+k]-scores["C"+k]
            for c in COLUMNS:
                n=z[c]["count"]
                a,b=z[c]["range"]
                assert a<=n<=b
                row.extend(["$"+str(n)+"$",f"$[{a},{b}]$"])
        assert len(row)==13
        rows.append(row)
    pair=r"r@{\hspace{2pt}}r"
    head=r" & \multicolumn{2}{c}{All} & \multicolumn{2}{c}{Gains} & \multicolumn{2}{c}{Other}"
    emit("same-query","l"+pair*6,[
        r" & \multicolumn{6}{c}{Familiar} & \multicolumn{6}{c}{Single} \\",
        r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
        "Term"+head*2+r" \\"],rows,
        ["role-totals/panels/*/"+z+"/terms" for z in ("primary","exchange")]+
        ["prefix-roles/panels/*/"+z+"/"+k for z in ("primary","exchange")
         for k in ("success","totals","flagged")],3.2,"footnotesize",1.12)


if __name__=="__main__":
    render(load("role-totals"),load("prefix-roles"))
    write("role-totals-tables",LOCATORS)
