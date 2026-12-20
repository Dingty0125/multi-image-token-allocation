"""One original instruction per request, two weightings, and replacement costs."""
from main_tables import emit, LOCATORS
from series import load, write
from paired_bootstrap_tables import percentage

PANELS = {"familiar":"Familiar","single":"Single","two":"Two cues","U":"U"}
Z = "photo-pool/"


def signed(x):
    return "$"+format(x,"+d")+"$" if x else "0"


def band(t):
    return "$["+str(t[1])+","+str(t[2])+"]$"


def pool(data):
    rows = []
    for k, label in {**PANELS, "requests":"Requests", "pairs":"Pairs"}.items():
        if k=="requests":
            rows.append(r"\midrule")
        d = data["panels"][k] if k in PANELS else data["joint"][k]
        row = [label]
        for t in ("all","gain"):
            a = d["cells"][t]
            r = d[t]
            net = [r[x]["observed"] for x in ("recorded","low","high")]
            assert a[1]-a[2] == net[0]
            row.extend([sum(a), a[2]+a[3], a[1]+a[3], signed(net[0]), r["recorded"]["radius"],
                        band(net)])
        for u in ("observed","forced"):
            q = d["opposite"][u]
            row.append(percentage(q["lower"],q["total"]))
        rows.append(row)
    hdr = r" & $K$ & $S$ & Net & $r$ & Flags"
    emit("pool-order","l"+"r"*14,
         [r" & \multicolumn{6}{c}{All} & \multicolumn{6}{c}{Gains} & \multicolumn{2}{c}{Both (\%)} \\",
          r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}\cmidrule(lr){14-15}",
          r"Panel & $n$"+hdr+r" & $G$"+hdr+r" & Seen & Free \\"],
         rows, [Z+"panels/*", Z+"joint/*"], 3.25, "footnotesize", 1.04)


def replace_o(data):
    rows = []
    for k, label in {**PANELS, "requests":"Requests"}.items():
        if k=="requests":
            rows.append(r"\midrule")
        d = data["replacement"][k]
        row = [label]+[signed(b-c) for a,b,c,e in d["by_anchor"]]
        for t in ("K","S"):
            r = d["changes"]
            row.extend([r[t+" "+a][0] for a in ["adds","misses","loses other"]])
            row.extend([signed(r[t][0]), band(r[t])])
        rows.append(row)
    hdr = r" & Add & Miss & Other & Net & Flags"
    emit("pool-losses","l"+"r"*14,
         [r" & \multicolumn{4}{c}{$S-K$ by $bo$} & \multicolumn{5}{c}{Replace O with 100}"
          r" & \multicolumn{5}{c}{Replace O with 001} \\",
          r"\cmidrule(lr){2-5}\cmidrule(lr){6-10}\cmidrule(lr){11-15}",
          r"Panel & 00 & 01 & 10 & 11"+hdr*2+r" \\"],
         rows,[Z+"replacement/*"], 3.65, "footnotesize", 1.04)


if __name__=="__main__":
    data = load("photo-pool")
    pool(data)
    replace_o(data)
    write("pool-tables",LOCATORS)
