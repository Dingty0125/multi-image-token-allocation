"""Final punctuation and both regraded page controls, conditional on the fixed inputs."""
from main_tables import LOCATORS,emit
from series import load,write


def point(v):
    return "$"+(f"{v:.2f}" if round(v,2) else "0.00")+"$"


def render(result):
    rows=[]
    check=load("page-onset")
    for key,name in (("poeval7","7B"),("poevals","Smol")):
        panel=result[key]
        if rows:rows.append(r"\midrule")
        s=panel["gains"]
        assert 0<=s["rescued"]<=s["terminal"]<=s["n"]<=834
        assert s["n"]==panel["original"]["score"]["positive"]
        for k,g in (("score","A"),("exact","E")):
            t=panel["original"][k]
            u=panel["normalized"][k]
            prior=check["panels"][key][k]
            assert t["positive"]==prior["positive"]["records"]
            for v in ("gain","P","Q","delta"):
                assert abs(t[v]-prior["points"][v])<1.e-9
            prefix=[s["n"],s["terminal"],s["rescued"]] if k=="score" else [""]*3
            rows.append([name if k=="score" else "",*prefix,g,u["joint"],u["positive"],u["groups"],
                         u["on_original"],*[point(u[v]) for v in ("gain","P","Q","delta")]])
    emit("page-period","lrrrlrrrrrrrr",[
        r" & \multicolumn{3}{c}{Original ANLS gains} & & \multicolumn{8}{c}{After trimming both sides} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){6-13}",
        r"Reader & Count & End & Match & Grade & $o{>}0$ & Rows & Groups & Shared & $G$ & $H$(P) & $H$(Q) & $\Delta$ \\"],
        rows,["page-period/*/gains","page-period/*/normalized"],4.15,"footnotesize",1.1)
    write("page-period-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    render(load("page-period"))
    print(list(LOCATORS))
