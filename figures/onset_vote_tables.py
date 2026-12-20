"""Vote-based sensitivity of gains and their recovery."""
import sys
from main_tables import emit,LOCATORS
from series import HERE,load,write
sys.path.insert(0,str(HERE.parent/"reproduction"))
from analysis import onset_votes as v


def render():
    panel=load("onset-votes")
    history=load("onset-history")
    assert v.analyze()==panel
    results=[]
    limits=[]
    for model in ("3","7"):
        key="mheval"+model
        if results:
            results.append(r"\midrule")
            limits.append(r"\midrule")
        d=panel[key]["all"]["designated"]
        a=history["panels"][key]["default"]
        assert d["gain"]==a["gains"]
        assert [d[m] for m in v.NAMES[1:]]==[a[k]["numerator"] for k in v.h.LEVELS]
        for mask,label in zip(v.MASKS,("All","Disjoint","Overlap"),strict=True):
            z=panel[key][mask]
            assert z["n"]=={"All":1088,"Disjoint":592,"Overlap":496}[label]
            row=[model+"B",label,z["n"]]
            bounds=[model+"B",label,z["flagged"]]
            for name in v.POINTS:
                for field in v.NAMES:
                    b=z[name][field]
                    row.append("$"+(str(b) if name=="designated" else f"{b/10:.1f}")+"$")
            for mode in ("envelope","free"):
                for field in v.NAMES:
                    l,u=z[mode][field]
                    assert z["free"][field][0]<=l<=u<=z["free"][field][1]
                    bounds.append(f"$[{l},{u}]$")
            results.append(row)
            limits.append(bounds)
    emit("onset-votes","llr"+"r"*12,[
         r" & & & \multicolumn{4}{c}{Designated} & \multicolumn{4}{c}{Fraction} & \multicolumn{4}{c}{Consensus} \\",
         r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}\cmidrule(lr){12-15}",
         r"Size & Pairs & $n$ & Gain & P & Q & Diff. & Gain & P & Q & Diff. & Gain & P & Q & Diff. \\"],
         results,["onset-votes/*/*/{designated,fraction,consensus}","onset-history/panels"],3,"footnotesize",1.08)
    emit("onset-vote-limits","llr"+"r"*8,[
         r" & & & \multicolumn{4}{c}{Vary the vote rule} & \multicolumn{4}{c}{Vary the rule and free flagged grades} \\",
         r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
         r"Size & Pairs & Flag & Gain & P & Q & Diff. & Gain & P & Q & Diff. \\"],
         limits,["onset-votes/*/*/{envelope,free}"],2.8,"footnotesize",1.08)
    write("onset-vote-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    render()
    print(list(LOCATORS))
