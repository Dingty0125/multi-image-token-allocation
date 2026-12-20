"""Separate opposite-direction corrections from those requiring the selected split."""
from main_tables import emit, LOCATORS
from series import load,write
from onset_tables import flags,pt,band,pair,PANEL

SETS=(("also","Both"),("other","O only"),("single","Singles"),("cross","All five"))


def render():
    source="onset-competitors"
    data=load(source)
    ci=[];results=[];voters=[]
    for key,name in PANEL:
        d=data["panels"][key]
        grades=[("default","D"),("literal","L")]
        if "votes" in d:
            assert d["default"]==d["literal"]
            grades=[("default","D,L")]
            if voters:voters.append(r"\midrule")
            for k,z in SETS[1:]:
                choice=d["votes"][k]
                for mode,pretty in (("fixed","Fixed"),("free","Free")):
                    voters.append([name,z,pretty]+[
                        flags(choice[mode][rule][m])
                        for rule in ("common","request") for m in ("gain","P","Q","change")])
        for grade,label in grades:
            if results:results.append(r"\midrule")
            x=d[grade]
            start=[name,label]
            errs=sum(x["errors"],[])
            row=start+errs
            assert errs[2]+errs[3]==x["cuts"]["any"]["observed"]["gain"]
            for t in ("P","Q","change"):
                p=x["interval"][t]
                assert p["numerator"]==x["cuts"]["other"]["observed"][t]
                row.extend((pt(p["point"]),band(p)))
            ci.append(row)
            for k,z in SETS:
                s=x["cuts"][k]
                y=s["observed"]
                count=lambda r:pair(r["C_to_M"],r["M_to_C"])
                results.append(start+[z,y["gain"],s["pairs"],s["misses"],
                    y["P"],y["Q"],count(y),count(s["clear"])]+[
                    flags(s["bounds"][t]) for t in ("P","Q","change")])
    emit("onset-competitors","ll"+"r"*10,[
        r" & & \multicolumn{4}{c}{B fails} & \multicolumn{2}{c}{Full prefix P} & \multicolumn{2}{c}{Question Q} & \multicolumn{2}{c}{Q minus P} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}",
        r"Panel & Grade & 00 & 01 & 10 & 11 & $H$ & 95\% limits & $H$ & 95\% limits & Diff. & 95\% limits \\"],
        ci,[source+"/panels/*/{default,literal}/{errors,interval}",source+"/bootstrap"],3.2,"footnotesize",1.08)
    emit("onset-competitor-counts","lll"+"r"*10,[
        r" & & & \multicolumn{3}{c}{Cases} & \multicolumn{2}{c}{Net} & \multicolumn{2}{c}{Switches} & \multicolumn{3}{c}{Freeing flags} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-13}",
        r"Panel & Grade & Set & Gains & Pairs & Miss & P & Q & All & Clear & P & Q & Diff. \\"],
        results,[source+"/panels/*/{default,literal}/cuts"],3.7,"footnotesize",1.055)
    emit("onset-competitor-votes","lll"+"r"*8,[
        r" & & & \multicolumn{4}{c}{One rule for the panel} & \multicolumn{4}{c}{One rule per request} \\",
        r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
        r"Panel & Set & Flags & Gains & P & Q & Diff. & Gains & P & Q & Diff. \\"],
        voters,[source+"/panels/*/votes/{other,single,cross}"],3.2,"footnotesize",1.08)
    write("onset-competitor-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    render()
    print(list(LOCATORS))
