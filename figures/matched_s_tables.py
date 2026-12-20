"""All site comparisons at matched nominal suffix sums."""
from main_tables import emit, LOCATORS
from paired_bootstrap_tables import percentage
from series import load,write

GROUPS={"familiar":"Familiar","single":"Single","two":"Two cues","U":"U",
        "evaluation":"Eval.","pool":"All"}
ACTIONS=(("000",144,144,144),("001",144,144,252),("Keep",144,144,288),("100",252,144,144),
         ("101",252,144,252),("X",252,144,288),("111",252,252,252),("Z",252,252,288))
SETS={"gain":"Kept","both_wrong":"Else","errors":"Fixed","all":"Hits"}
NAMES={"sites252":"Sites at 252","sites288":"Sites at 288","change":"Difference","suffix":"X minus 101"}
MID=r"\midrule"


def signed(v):
    return "$"+format(v,"+d")+"$" if v else "0"


def span(l,h):
    assert l<=h
    return "$["+str(l)+","+str(h)+"]$"


def main(s):
    t=s["panels"]["evaluation"]
    rows=[]
    for sites,arms in (("144/144",("001","Keep")),("252/36",("101","X"))):
        line=[sites]
        for k in arms:
            a=t["hits"][k]
            line+=[a["gain"],a["both_wrong"],format(a["all"],",")]
        rows.append(line)
    for name in ("Change","Radius"):
        line=[name]
        for k in ("sites252","sites288"):
            for m in ("gain","both_wrong","all"):
                q=s["family"][k+"."+m]
                n=q["net"][0]
                assert t["contrasts"][k][m]["net"]==n
                line.append(signed(n) if name=="Change" else q["radius"])
        rows.append(line)
    emit("matched-s-main","lrrrrrr",[
        r"&\multicolumn{3}{c}{Suffix 252/36} &\multicolumn{3}{c}{Suffix 288/0}\\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Sites & Kept & Else & Hits & Kept & Else & Hits \\"],
        [rows[0],rows[1],MID,rows[2],rows[3]],
        ["matched-s/panels/evaluation/hits","matched-s/family"],3.1,"small",1.04)


def bygroup(s):
    rows=[]
    for left,right in (("familiar","single"),("two","U"),("evaluation","pool")):
        if rows:rows.append(MID)
        for name,k,p,q in ACTIONS:
            line=[GROUPS[left],name,k,p,q]
            for t in (left,right):
                z=s["panels"][t]
                if t==right:line.append(GROUPS[right])
                a=z["hits"][name]
                assert a["all"]==z["n"]["correct"]+a["errors"]-a["lost"]
                assert a["gain"]+a["both_wrong"]==a["errors"]
                line+=[format(a["all"],","),a["gain"],a["both_wrong"],a["errors"],a["lost"],z["flags"][name]]
            rows.append(line)
    emit("matched-s-counts","llrrrrrrrrrlrrrrrr",[
        r"Panel & Rule & $k$ & $u$ & $s$ & Hits & Kept & Else & Fixed & Lost & Flags & Panel & Hits & Kept & Else & Fixed & Lost & Flags \\"],
        rows,["matched-s/panels/*/hits","matched-s/panels/*/flags"],2.5,"small",1.02)
    meta=[]
    for key,t in GROUPS.items():
        z=s["panels"][key]
        n=z["n"]
        meta.append([t,z["pairs"],format(n["all"],","),z["preview_errors"],z["marked"],
                     format(n["correct"],","),n["gain"],n["both_wrong"],format(n["errors"],",")])
    emit("matched-s-sets","lrrrrrrrr",[
        r"Panel & Pairs & Requests & Wrong & Marked & Correct & Gains & Shared & Errors \\"],
        meta,["matched-s/panels/*"],5.3,"small",1.02)


def family(s):
    p=s["panels"]["evaluation"]["contrasts"]
    lines=[]
    for k,label in NAMES.items():
        if lines:lines.append(MID)
        for m,q in SETS.items():
            t=s["family"][k+"."+m]
            c=p[k][m]
            n,l,h=t["net"]
            r=t["radius"]
            assert (n,l,h)==(c["net"],c["low"],c["high"])
            assert 320*t["below"]<319*t["total"]<=320*t["through"]
            assert t["sign"]==int(n-r>0 and l>0)-int(n+r<0 and h<0)
            lines.append([label,q,*c["counts"],signed(n),r,span(n-r,n+r),span(l,h),
                          percentage(t["below"],t["total"]),percentage(t["through"],t["total"]),
                          (r"$+$" if t["sign"]>0 else r"$-$" if t["sign"]<0 else "--")])
    emit("matched-s-family","llrrrrrrrrrrrr",[
        r"Contrast & Set & $-2$ & $-1$ & $0$ & $1$ & $2$ & Net & $r$ & Band & Regrade & Below & Through & Sign \\"],
        lines,["matched-s/family","matched-s/panels/evaluation/contrasts"],3.1,"small",1.05)


def other(s):
    panels=s["panels"]
    rows=[]
    for i,k in enumerate(("X-Z","X-111","Keep-001","Keep-101","101-111","Z-111")):
        t=panels["evaluation"]["contrasts"][k]
        line=[k.replace("-"," minus ")]
        for m in (*SETS,"correct"):
            c=t[m]
            line.extend([signed(c["net"]),span(c["low"],c["high"])])
        rows.append(line)
    emit("matched-s-other","l"+"rr"*5,[
        "&"+" & ".join(r"\multicolumn{2}{c}{"+lbl+"}" for lbl in (*SETS.values(),"Correct"))+r" \\",
        "Contrast"+5*r" & Net & Regrade"+r" \\"],
        rows,["matched-s/panels/evaluation/contrasts"],3.85,"small",1.05)
    if s["hindsight_status"]!="matched":
        assert s["hindsight"]=={}
        return
    rows=[]
    for k,label in SETS.items():
        q=s["hindsight"]["evaluation"][k]
        assert q["win"]-q["lose"]==q["net"]
        rows.append([label,q["both"],q["win"],q["lose"],q["neither"],signed(q["net"]),span(q["low"],q["high"])])
    emit("matched-s-any","lrrrrrr",[
        r"Set & Both & X alone & Any alone & Neither & Net & Regrade \\"],
        rows,["matched-s/hindsight/evaluation"],6.1,"small",1.04)


def render(s):
    main(s)
    bygroup(s)
    family(s)
    other(s)
    write("matched-s-tables",LOCATORS)


if __name__=="__main__":
    render(load("matched-s"))
