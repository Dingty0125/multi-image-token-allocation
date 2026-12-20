"""Display scores, additions, lost answers and sensitivity for the complete photo grid."""
from fractions import Fraction as F

from main_tables import emit, LOCATORS
from series import load, write
from paired_bootstrap_tables import percentage

LABELS = {"familiar":"Familiar","single":"Single","two":"Two cues","U":"U",
          "completed":"F + S","previous":"T + U","all":"All"}
ARM = tuple(format(j,"03b") for j in range(8))
Z = "eight-choices/"
SRC = [Z+"panels/*",Z+"pools/*"]


def signed(x):
    return "$"+format(x,"+d")+"$" if x else "0"


def band(t):
    return "$["+str(t[1])+","+str(t[2])+"]$"


def report(data):
    return {k:(data["panels"] if k in data["panels"] else data["pools"])[k] for k in LABELS}


def family(data):
    rows = []
    base = data["pools"]["completed"]["arms"]
    for name,letter in (("111.all","All"), ("100.all","All"), ("001.all","All"),
                        ("100.gains","Gains"), ("001.gains","Gains"), ("111.triple","Triple")):
        arm,key = name.split(".")
        r = data["primary"][name]
        score = dict(all="hits",gains="kept",triple="value3")[key]
        a,b = [base[k][score] if key=="triple" else base[k][score][0] for k in ("101",arm)]
        val,low,high = r["net"]
        assert val==a-b and low<=val<=high
        if name in ("100.gains","111.triple"):
            rows.append(r"\midrule")
        rad=r["radius"]
        rows.append([letter,arm,a,b,signed(val),band(r["net"]),rad,
                     percentage(r["below"],r["total"]),percentage(r["through"],r["total"]),
                     "Yes" if r["stable"] else "No"])
    emit("eight-family","lcrrrrrrrc",
         [r"Score & Alt. & 101 & Alt. & Net & Flags & $r$ & $<r$ (\%) & $\leq r$ (\%) & Both \\"],
         rows, [Z+"primary/*",Z+"pools/completed/arms"], 6.6, "small",1.045)


def profiles(data):
    rows = []
    for k,r in report(data).items():
        if k=="completed":rows.append(r"\midrule")
        p=r["meta"]
        z=[LABELS[k],p["requests"],r["gains"][0],p["errors"],p["marked_requests"]]
        for code in ("000","001","100","101"):
            a=r["prefix"][code]
            z.extend([signed(a[0]),band(a)])
        rows.append(z)
    h=r" & Net & Flags"
    emit("eight-prefix","l"+"r"*12,
         [r"& & & & & \multicolumn{2}{c}{000$-$010} & \multicolumn{2}{c}{001$-$011}"
          r" & \multicolumn{2}{c}{100$-$110} & \multicolumn{2}{c}{101$-$111} \\",
          r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}",
          r"Panel & $n$ & $G$ & Err. & Marked"+h*4+r" \\"],
         rows,SRC,5.0,"footnotesize",1.055)


def choices(data):
    rows = []
    for k,r in report(data).items():
        if rows:rows.append(r"\midrule")
        for i,v in enumerate(ARM):
            a=r["arms"][v]
            row=[LABELS[k] if i==0 else "",v]
            row.extend(a[z][0] for z in ("hits","kept","add","miss","other"))
            row.append(a["value3"])
            for z in ("all","gains","triple"):
                row.extend((signed(a[z][0]),band(a[z])))
            rows.append(row)
    h=r" & Net & Flags"
    emit("eight-choices","lc"+"r"*12,[
        r"& & \multicolumn{2}{c}{Successes} & \multicolumn{3}{c}{vs.\ 111} & "
        r"& \multicolumn{2}{c}{All} & \multicolumn{2}{c}{Gains} & \multicolumn{2}{c}{Triple} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){9-10}\cmidrule(lr){11-12}\cmidrule(lr){13-14}",
        r"Panel & Bits & All & Kept & Add & Miss & Other & Triple"+h*3+r" \\"],
        rows,SRC,4.0,"footnotesize",0.955)

def neutral(data):
    """Fix the 000-to-111 corrections. Ratios compare the predicted photo to its partner."""
    rows=[]
    base=data["pools"]["all"]
    assert base["meta"]["requests"]==4220 and base["gains"][0]==522
    for bits in ("000","001","100","101","111"):
        v=base["arms"][bits]
        count,pre,total=[7 if x=="1" else 1 for x in bits]
        assert pre==(7 if bits=="111" else 1)
        key=F(total,count)
        scores=[v["hits"][0],v["kept"][0],v["miss"][0]]
        assert scores[1]+scores[2]==base["gains"][0]
        rows.append([bits,count,total,"$"+str(key)+"$",*scores])
    emit("eight-neutral","crrrrrr",
         [r"Bits & Sites & Suffix & Key & All & Kept & Miss \\"],
         rows,[Z+"pools/all/arms",Z+"pools/all/gains",Z+"pools/all/meta"],4.25,"small",1.02)


def leader_text(intervals):
    runs=[]
    for arm,(lo,hi) in sorted(intervals.items(),key=lambda z:(F(z[1][0]),z[0])):
        assert F(lo)>=1
        if hi is not None:
            assert F(hi)>=F(lo)
            span="["+lo+","+hi+"]"
        else:
            span="["+lo+r",\infty)"
        runs.append(arm+r"\enspace $"+span+"$")
    return r"\quad ".join(runs) or r"\emph{None}"


def frontier(data):
    rows = []
    for k,r in report(data).items():
        if k=="completed":rows.append(r"\midrule")
        rows.append([LABELS[k],leader_text(r["envelope"]),
                     leader_text(data["sensitivity"][k]["universal"])])
    emit("eight-frontier","lll",[r"Panel & Recorded grades & Under every allowed regrading \\"],
         rows,[*SRC,Z+"sensitivity/*/universal"],8.25,"small",1.065)


def changes(data):
    mix=[]
    law=[]
    for k,title in LABELS.items():
        if k=="completed":
            mix.append(r"\midrule")
            law.append(r"\midrule")
        for m in ("QP","PQ"):
            entry=data[k][m]
            tag={"familiar":"F","single":"S","two":"T"}.get(k,title)
            a=[tag if m=="QP" else "",m]
            b=list(a)
            for part in ("kept","left","joined"):
                a.extend(entry["split"][part])
            a.extend([entry["eligible"],entry["read"]])
            for key in ("ordinary","matched","shift"):
                r=entry["terms"][key]
                b.extend([signed(r["net"][0]),band(r["net"]),r["radius"]])
            mix.append(a)
            law.append(b)
    h=r" & $n$ & M & C"
    emit("eight-mix","lc"+"r"*11,[
        r" & & \multicolumn{3}{c}{Retained} & \multicolumn{3}{c}{Departing}"
        r" & \multicolumn{3}{c}{Entering} & \multicolumn{2}{c}{Extra grades} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-13}",
        "Panel & Pair"+h*3+r" & Eligible & Used \\"],
        mix,["eight-anchors/*/*/split","eight-anchors/*/*/eligible","eight-anchors/*/*/read"],
        2.12,"footnotesize",1.075)
    h=r" & Net & Flags & $r$"
    emit("eight-shift","lc"+"r"*9,[
        r" & & \multicolumn{3}{c}{Ordinary} & \multicolumn{3}{c}{Matched}"
        r" & \multicolumn{3}{c}{Shift} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        "Panel & Pair"+h*3+r" \\"],
        law,["eight-anchors/*/*/terms"],1.68,"footnotesize",1.075)


if __name__=="__main__":
    data=load("eight-choices")
    family(data)
    profiles(data)
    choices(data)
    neutral(data)
    frontier(data)
    changes(load("eight-anchors"))
    write("eight-tables",LOCATORS)
