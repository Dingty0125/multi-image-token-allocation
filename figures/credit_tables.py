"""Document contributions on movements of records and of thresholds within records."""
from itertools import product
from main_tables import LOCATORS,emit,fmt
from series import load,write,READERS,SCHEDULES,FIELDS


def comparison():
    changes=load("recovery-across")
    aligned=load("improvement-count")
    data=load("credit-turnover")
    rows=[]
    for field,r,mode in product(FIELDS,READERS,SCHEDULES):
        name="kdeval"+r+"."+mode
        item=data[name+"."+field]
        means=item["estimate"]
        classes=item["counts"]
        old=changes[field]
        assert item["rows"]==sum(classes.values())==834 and item["groups"]==173
        assert classes["overlap"]+classes["disjoint"]==aligned[field]["tables"][name]["improved_both"]
        for quantity,part,term in (("total","change","change"),("S","components","shared"),("E","components","composition")):
            assert abs(means[quantity]-old[part]["terms"][name+"."+term]["estimate"])<1e-10
        assert abs(means["E"]-sum(means[k] for k in ("low_only","high_only","disjoint","overlap")))<1e-10
        assert abs(means["total"]-means["twice"]-means["once"])<1e-10
        if mode=="fixed" and rows:
            rows.append(r"\addlinespace[2pt]")
        labels=("low_only","high_only","disjoint","overlap")
        rows.append(["D" if field=="score" else "L",r+"B","F" if mode=="fixed" else "N",
                     *[classes[j] for j in labels],*[fmt(means[j]) for j in labels],
                     *[fmt(means[k]) for k in ("S","E","once","twice","total")]])
    emit("credit-turnover","lcl"+"r"*13,[
         r"& & & \multicolumn{4}{c}{Questions} & \multicolumn{4}{c}{Contributions to $E$} & \multicolumn{2}{c}{By threshold} & \multicolumn{2}{c}{By question} & \\",
         r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}\cmidrule(lr){12-13}\cmidrule(lr){14-15}",
         r"Gr. & Size & Path & Low & High & Apart & Meet & Low & High & Apart & Meet & $S$ & $E$ & Once & Twice & $\Delta H$ \\"],
         rows,["credit-turnover","recovery-across","improvement-count"],3.18,"footnotesize",1.07)


if __name__=="__main__":
    comparison()
    write("credit-tables",LOCATORS)
    print(list(LOCATORS))
