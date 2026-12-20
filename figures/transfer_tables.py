"""All wordings on the same corrections, and a six-contrast pair sensitivity check."""
from main_tables import emit, LOCATORS
from series import load, write
from paired_bootstrap_tables import percentage

ARMS = ("000", "001", "010", "011", "100", "101", "110", "111")
Z = "hint-transfer/primary"


def signed(x):
    return "$"+format(x,"+d")+"$" if x else "0"


def frozen(d):
    rows = []
    blocks = [(k, d["frozen"][k], "UNAX") for k in "UNAX"]
    blocks.extend((label, d["partitions"][key], "NA") for label, key in
                  [("Retain", "retained"), ("Depart", "departures"),
                   ("Pass", "depart_pass"), ("Fail", "depart_fail")])
    for name, v, words in blocks:
        if rows:
            rows.append(r"\midrule")
        for w in words:
            a = v["answers"][w]
            block = [name, v["size"], v["miss"]] if w == words[0] else [""]*3
            rows.append(block+[w]+[a[k][0] for k in ARMS]
                        +[signed(a[k][0]) for k in ("PP","QQ","QP","shift")])
    names = " & ".join(ARMS)
    emit("transfer-all", "lrrc"+"r"*12,
         [r"Set & $n$ & Err & Text & "+names+r" & PP & QQ & QP & Shift \\"],
         rows, [Z+"/frozen/*", Z+"/partitions/*"], 4.25, "footnotesize", 1.01)


def band(t):
    return "$["+str(t[1])+","+str(t[2])+"]$"


def sensitivity(d):
    rows = []
    for key, label in (("PP", "PP at A"), ("QQ", "QQ at A"), ("QP", "QP at A"),
                       ("shift","Shift at A"), ("A_MQ_vs_A_B",r"$\mathrm M_{\rm Q}$(A) $-$ B(A)"),
                       ("N_MQ_vs_A_B",r"$\mathrm M_{\rm Q}$(N) $-$ B(A)")):
        s = d["empirical"][key]
        values = [s[k]["observed"] for k in ("recorded","lower","upper")]
        if key == "N_MQ_vs_A_B":
            other = "--"
        else:
            term = "net" if key == "A_MQ_vs_A_B" else key
            assert d["named"]["frozen"]["outcomes"][term] == values
            other = band(d["named"]["reselect"]["outcomes"][term])
        rows.append([label, signed(values[0]), band(values), other, s["recorded"]["radius"],
                     percentage(s["upper"]["negative"],174**174),
                     percentage(s["lower"]["positive"],174**174)])
    emit("transfer-limits","lrrrrrr",
         [r"Comparison & Net & Fixed & Recount & $r$ & $p_-$ & $p_+$ \\"],
         rows, [Z+"/named", Z+"/empirical"], 7.2, "footnotesize", 1.04)


if __name__=="__main__":
    data = load("hint-transfer")
    assert data["primary"] == data["exchange"]
    frozen(data["primary"])
    sensitivity(data["primary"])
    write("transfer-tables",LOCATORS)
