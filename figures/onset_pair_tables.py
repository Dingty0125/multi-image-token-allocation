"""Check the two-display comparison and the fixed linear photo rule."""
import sys
from main_tables import emit, LOCATORS
from series import HERE, load, write

sys.path.insert(0,str(HERE.parent/"reproduction"))
from analysis import onset_displays, onset_order


def interval(z):
    return f"$[{z[0]},{z[1]}]$"


def render():
    obj=load("onset-displays")
    assert obj==onset_displays.analyze()
    history=load("onset-history")
    rows=[]
    for name,title in (("mheval3","Photo 3"),("mheval7","Photo 7"),
                       ("mceval3","Test 3"),("mceval7","Test 7")):
        for g,label in (("default","D"),("literal","L")):
            v=obj[name][g]
            h=history["panels"][name][g]
            assert v["one"]+2*v["both"]==h["gains"]
            assert v["counts"]["and_reverse"]==0
            assert v["consistent"]==v["both"]
            for key in ("twice","reverse_twice"):
                assert v["limits"][key]==[0,0]
            for key,field in (("forward","C_to_M"),("reverse","M_to_C")):
                assert sum(z[key] for z in v["slot"].values())==h[field]
            if name.startswith("mh"):
                assert v==obj[name]["literal"]
                if g=="literal":
                    continue
                label="D,L"
            a=v["counts"]["and_switch"]
            rows.append([title,label,v["one"],v["both"],v["pairs"],v["PM"],v["PC"],v["QM"],v["QC"],
                      a,v["forward_displays"],*[interval(v["limits"][s]) for s in
                                                 ("prefix","question","difference","and_switch")]])
    emit("onset-displays","llrrrrrrrrrrrrr",[
        r" & & \multicolumn{3}{c}{Questions} & \multicolumn{2}{c}{P} & \multicolumn{2}{c}{Q} & & & \multicolumn{4}{c}{Flag bounds} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){12-15}",
        r"Panel & Grade & One & Both & Pairs & M & C & M & C & AND & F & P & Q & Diff. & AND \\"],
        rows,["onset-displays","onset-history/panels"],3.1,"footnotesize",1.08)
    example=load("onset-order")
    assert example==onset_order.analyze()
    scores=example["scores"]
    rows=[]
    for p in ("P","Q"):
        rows.append([p,*[f"${v:.3f}$" for v in scores[p]],"$"+example["answers"][p]+"$"])
    emit("onset-order","lrrrrr",[r"Start & B & M & C & O & Success \\"],
        rows,["onset-order/scores","onset-order/answers"],3.5,"small",1.05)
    write("onset-paired-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    render()
    print(list(LOCATORS))
