"""Fixed original corrections and paired target choice after clause deletion."""
from main_tables import emit, LOCATORS
from series import load, write

PANELS = [("mheval7", "Photo 7B"), ("mheval3", "Photo 3B"),
          ("mceval7", "CORD 7B"), ("mceval3", "CORD 3B")]
ARMS = ("B", "MP", "MQ", "CP", "CQ", "O")
TEXT = {"original": "Full", "bare": "Bare", "change": "Diff."}
AB = r"B & $\mathrm M_{\rm P}$ & $\mathrm M_{\rm Q}$ & $\mathrm C_{\rm P}$ & $\mathrm C_{\rm Q}$ & O"


def signed(x):
    return "$"+format(x, "+d")+"$" if x else "0"


def band(t):
    s, l, h = t
    assert l <= s <= h
    return [signed(s), "$["+str(l)+","+str(h)+"]$"]


def levels(data):
    rows = []
    for key, name in PANELS:
        p = data[key]
        if rows:
            rows.append(r"\midrule")
        for w in ("original", "bare"):
            line = [name if w == "original" else "", TEXT[w]]
            for u in ("all", "gains"):
                line.append(p["requests" if u == "all" else "gains"])
                line.extend(p["levels"][u][w][a][0] for a in ARMS)
            rows.append(line)
    emit("erasure-levels", "ll"+"r"*14,
         [r"& & \multicolumn{7}{c}{All requests} & \multicolumn{7}{c}{Fixed original gains} \\",
          r"\cmidrule(lr){3-9}\cmidrule(lr){10-16}",
          r"Panel & Text & $n$ & "+AB+r" & $n$ & "+AB+r" \\"],
         rows, ["erasure/*/levels"], 3.8, "footnotesize", 1.04)


def contrasts(data):
    rows = []
    for key, name in PANELS:
        p = data[key]
        if rows:
            rows.append(r"\midrule")
        for w in TEXT:
            line = [name if w == "original" else "", TEXT[w]]
            for col in ("PP", "QQ", "QP", "shift"):
                line.extend(band(p["contrasts"]["gains"][w][col]))
            rows.append(line)
    emit("erasure-nets", "ll"+r"r@{\hspace{3pt}}r"*4,
         [r"Panel & Text & PP & Range & QQ & Range & QP & Range & Shift & Range \\"],
         rows, ["erasure/*/contrasts/gains"], 5.1, "footnotesize", 1.045)


def opposite(data):
    rows = []
    for key, name in PANELS:
        p = data[key]
        if rows:
            rows.append(r"\midrule")
        for a in ARMS:
            v = p["opposite"][a]
            line = [name if a == "B" else "", p["cue_orders"] if a == "B" else "",
                    AB.split(" & ")[ARMS.index(a)], v["neither"], v["one"]]
            count, rng = band(v["both"])
            line.extend([v["both"][0], rng, *band(v["excess"]), v["orders"],
                         v["pairs"], v["same_cue_both_orders"]])
            rows.append(line)
    emit("erasure-opposite", "lrc"+"r"*9,
         [r"Panel & Units & Arm & Neither & One & Both & Range & Excess & Range & Orders & Pairs & Repeat \\"],
         rows, ["erasure/*/opposite"], 3.45, "footnotesize", 1.05)


if __name__ == "__main__":
    values = load("erasure")
    levels(values)
    contrasts(values)
    opposite(values)
    write("erasure-tables", LOCATORS)
