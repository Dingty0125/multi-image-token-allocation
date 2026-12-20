"""Sensitivity of the matched photo comparisons to recorded cue agreement."""
from main_tables import emit, LOCATORS
from matched_s_tables import signed, span
from paired_bootstrap_tables import percentage
from series import load, write

SETS={"all":"Hits","gain":"Kept","both_wrong":"Shared"}
ARMS=("000","001","Keep","100","101","X","111","Z")
MID=r"\midrule"


def bands(packet, source, label, schedule, summary, gap):
    rows=[]
    previous=None
    for term,mask in schedule:
        tag=term+"."+mask
        if previous and previous!=term:rows.append(MID)
        previous=term
        t=packet["family"][tag]
        v=summary["contrasts"][term][mask]
        n,lo,hi=t["net"]
        assert (n,lo,hi)==(v["net"],v["low"],v["high"])
        d=t["denominator"]
        assert d==20*len(schedule)
        assert d*t["below"]<(d-1)*t["total"]<=d*t["through"]
        r=t["radius"]
        assert t["sign"]==int(n>r and lo>0)-int(n< -r and hi<0)
        mark={1:"$+$",0:"--",-1:"$-$"}[t["sign"]]
        rows.append([term.replace("-"," minus "),SETS[mask],v["win"],v["loss"],signed(n),
                     r,span(n-r,n+r),span(lo,hi),percentage(t["below"],t["total"]),
                     percentage(t["through"],t["total"]),mark])
    assert {k+"."+m for k,m in schedule}==set(packet["family"])
    emit(label,"llrrrrrrrrr",[
        r"Contrast & Set & Won & Lost & Net & $r$ & Band & Regrade & Below & Through & Sign \\"],
        rows,[source+"/family",source+"/panels"],gap,"small",1.04)


def split(s):
    rows=[]
    block=s["panels"]
    for code,tag in (("aligned","Both"),("remaining","Rest"),("full","All")):
        if rows:rows.append(MID)
        for name,txt in (("single","Single"),("two","Two cues"),("U","U"),("evaluation","Eval.")):
            t=block[code][name]
            n=t["n"]
            row=[tag,txt,t["pairs"],t["cues"],n["all"],t["preview_errors"],n["gain"],n["both_wrong"]]
            for arm in ("Keep","101","X","Z"):
                a=t["hits"][arm]
                assert a["all"]==n["correct"]-a["lost"]+a["gain"]+a["both_wrong"]
                row.extend((a["gain"],a["both_wrong"],a["all"]))
            rows.append(row)
    emit("aligned-policy-counts","ll"+"r"*18,[
        r"& & & & & & & & " + " & ".join(r"\multicolumn{3}{c}{"+k+"}" for k in ("Keep","101","X","Z"))+r" \\",
        r"\cmidrule(lr){9-11}\cmidrule(lr){12-14}\cmidrule(lr){15-17}\cmidrule(lr){18-20}",
        r"Set & Panel & Pairs & Cues & $n$ & Err. & $G$ & $F$ & $g$ & $f$ & Hits & $g$ & $f$ & Hits & $g$ & $f$ & Hits & $g$ & $f$ & Hits \\"],
        rows,["aligned-policy/panels"],3.0,"footnotesize",1.055)


def render(packet):
    split(packet)
    schedule=[(term,m) for term in ("101-Keep","X-Keep","X-101") for m in SETS]
    bands(packet,"aligned-policy","aligned-policy-family",schedule,
          packet["panels"]["aligned"]["evaluation"],4.6)
    write("aligned-policy-tables",LOCATORS)


if __name__=="__main__":
    render(load("aligned-policy"))
