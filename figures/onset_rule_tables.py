"""Sharp bounds for a common vote rule within groups of differing sizes."""
import sys
from main_tables import emit,LOCATORS
from series import HERE,load,write
sys.path.insert(0,str(HERE.parent/"reproduction"))
from analysis import onset_rules as r


def render():
    raw=load("onset-rules")
    assert raw==r.analyze()
    rows=[]
    for key in ("mheval3","mheval7"):
        if rows:rows.append(r"\midrule")
        for group,size in zip(r.GROUPS,(1088,8,4,1),strict=True):
            z=[key[-1]+"B",group.title(),f"{size:,}"]
            for field in ("recorded","free"):
                for metric in r.v.NAMES:
                    a,b=raw[key][field][group][metric]
                    z.append(f"$[{a},{b}]$")
            rows.append(z)
    emit("onset-rules","llr"+"r"*8,[
         r"& & & \multicolumn{4}{c}{Vary the rule by group} & \multicolumn{4}{c}{Also free flagged grades} \\",
         r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
         r"Size & Group & Rows & Gain & P & Q & Diff. & Gain & P & Q & Diff. \\"],
         rows,["onset-rules/*/{recorded,free}"],2.9,"footnotesize",1.06)
    write("onset-rule-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    render()
    print(list(LOCATORS))
