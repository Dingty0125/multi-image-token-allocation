"""All corrections of the equal split and the role of the allocator."""
from main_tables import emit,LOCATORS
from series import load,write
from paired_bootstrap_tables import percentage

PANELS={"familiar":"Familiar","single":"Single","two":"Two cues","U":"U",
        "evaluation":"Eval.","pool":"All"}
NAMES={"000":"000","111":"111","001":"001","keep":"Keep","101":"101","maximum":"Any"}
TAGS=("gain","both_wrong","errors")
BREAK=r"\midrule"


def full(z):
    display=z["evaluation"]
    rows=[]
    for k,name in NAMES.items():
        if k in ("001","maximum"):rows.append(BREAK)
        a=display["hits"][k]
        assert a["all"]==display["n"]["correct"]+a["errors"]-a["lost"]
        rows.append([name,format(a["all"],","),a["gain"],a["both_wrong"],a["errors"],a["lost"]])
    emit("error-main","lrrrrr",[r"Rule & Hits & Kept & Else & Fixed & Lost \\"],rows,
         ["baseline-errors/panels/evaluation/hits","baseline-errors/panels/evaluation/n"],4.0,"small",1.035)


def margins(z):
    rows=[]
    for t,label in PANELS.items():
        q=z[t]
        if t in ("evaluation","pool"):rows.append(BREAK)
        for k in ("keep","maximum"):
            line=[label,NAMES[k]]
            for m in TAGS:
                c=q["contrasts"][k][m]
                assert c["net"]==c["win"]-c["lose"]
                assert c["net"]==q["hits"][k][m]-q["hits"]["101"][m]
                line.extend([c["win"],c["lose"],"$"+format(c["net"],"+d")+"$",
                             "$["+str(c["low"])+","+str(c["high"])+"]$"])
            rows.append(line)
    emit("error-contrasts","ll"+"rrrr"*3,[
        r" & & \multicolumn{4}{c}{Kept} & \multicolumn{4}{c}{Else} & \multicolumn{4}{c}{Fixed} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}",
        "Panel & Rule"+3*" & Win & Lose & Net & Recount"+r" \\"],rows,
        ["baseline-errors/panels/*/contrasts"],4.6,"small",1.055)


def percent_bound(count,total,up):
    assert 0<=count<=total
    v=(count*10000+int(up)*(total-1))//total
    return str(v//100)+"."+str(v%100).zfill(2)


def repeated(src):
    n=src["total"]
    rows=[]
    for k,q in src["comparisons"].items():
        if rows:rows.append(BREAK)
        for t,label in (("observed","Recorded"),("universal","All regradings")):
            b=q[t]
            low,high=b["joint"]
            rows.append([NAMES[k],label,*[percentage(b[m]["strict"],n) for m in TAGS],
                         percent_bound(low,n,False),percent_bound(high,n,True)])
    emit("error-signs","llrrrrr",[
         r" & & \multicolumn{3}{c}{Strict sign of the net} & \multicolumn{2}{c}{First two jointly} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
         r"Rule & Grades & Kept $<0$ & Else $>0$ & Fixed $>0$ & Lower & Upper \\"],
         rows,["baseline-errors/resampling"],7.7,"small",1.05)


if __name__=="__main__":
    s=load("baseline-errors")
    full(s["panels"])
    margins(s["panels"])
    repeated(s["resampling"])
    write("error-tables",LOCATORS)
