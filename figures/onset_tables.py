"""Regenerate the earlier paired-onset comparisons and the exact causal counterexample."""
import sys
from main_tables import emit, LOCATORS
from series import HERE, load, write

sys.path.insert(0, str(HERE.parent/'reproduction'))
from analysis import onset_exact
from rerun import onset_history

PANEL=(("mheval3","Photo 3"),("mheval7","Photo 7"),("mceval3","Test 3"),("mceval7","Test 7"))
LEVELS=("H_full","H_question","delta_H")


def pt(x):
    return f"${x:.2f}$"


def band(row):
    return f"$[{row['low']:.2f},{row['high']:.2f}]$"


def pair(a,b):
    return f"${a}/{b}$"


def flags(a):
    return f"$[{a[0]},{a[1]}]$"


def histories(report):
    effects, matrix, stress = [], [], []
    for k,p in PANEL:
        z=report["panels"][k]
        if k.startswith('mh'):
            assert z["default"]==z["literal"]
            choices=[("default","D,L")]
        else:
            choices=[("default","D"),("literal","L")]
        for grade,l in choices:
            a=z[grade]
            header=[p,l]
            row=header+[a["gains"],a["changed"]]
            for label in LEVELS:
                value=a[label]
                row.extend([pt(value["point"]),band(value)])
            effects.append(row)
            mat=a["matrix"]
            assert len(mat)==4 and len(mat[0])==4 and sum(map(sum,mat))==a["gains"]
            net=a["strata"]["01"]
            assert a["delta_H"]["numerator"]==net["change"]
            assert net["change"]==net["question"]-net["full"]
            def vector(arr):
                return "$"+r",\,".join(str(x) for x in arr)+"$"
            matrix.append(header+[vector(r) for r in mat]+[
                net["full"],net["question"],net["change"],a["overall"]["change"]-net["change"]])
            b=a["bounds"]
            stress.append(header+[z["flagged_requests"],pair(a["C_to_M"],a["M_to_C"]),
                pair(a["clear_C_to_M"],a["clear_M_to_C"])]+[
                flags(b[label]) for label in ("C_to_M","M_to_C",*LEVELS,"delta_H_independent")])
    emit("onset-native","llrrrrrrrr",[
        r" & & & & \multicolumn{2}{c}{Full prefix P} & \multicolumn{2}{c}{Question Q} & \multicolumn{2}{c}{Q minus P} \\",
        r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
        r"Panel & Grade & Gains & Moved & $H$ & 95\% limits & $H$ & 95\% limits & Diff. & 95\% limits \\"],
        effects,["onset-history/panels","onset-history/bootstrap"],3.5,"small",1.08)
    emit("onset-matrix","llrrrrrrrr",[
        r" & & \multicolumn{4}{c}{Starting cell under P} & \multicolumn{4}{c}{Signed counts} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        r"Panel & Grade & Neither & C only & M only & Both & P & Q & Diff. & Rest \\"],
        matrix,["onset-history/panels"],4.1,"small",1.08)
    emit("onset-native-flags","llrrrrrrrrr",[
        r"Panel & Grade & Flag & All & Clear & C to M & M to C & P & Q & Diff. & Separate \\"],
        stress,["onset-history/panels"],3.5,"footnotesize",1.08)


def proof(data):
    rows=[]
    for k,t in onset_exact.SETTINGS:
        q,p=[data["settings"][str(k)+"."+str(t)+"."+v] for v in "QP"]
        rows.append([k,t,*q["bins"],*p["bins"]])
    emit("onset-exact","rrrrrrrrrr",[
        r" & & \multicolumn{4}{c}{Q} & \multicolumn{4}{c}{P} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
        r"$K$ & $T$ & B & M & C & O & B & M & C & O \\"],
        rows,["onset-exact/settings"],2.2,"footnotesize",1.06)


def render():
    z=load("onset-history")
    assert z==onset_history.report()
    histories(z)
    x=load("onset-exact")
    assert x==onset_exact.analyze()
    proof(x)
    write("onset-native-tables",LOCATORS)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    render()
    print(list(LOCATORS))
