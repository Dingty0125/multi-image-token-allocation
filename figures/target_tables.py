"""Joint and recurring errors on the same intended photo."""
from main_tables import emit, LOCATORS
from series import load, write

LABELS = {"familiar":"Familiar", "single":"Single", "two":"Two cues"}
DESIGNS = [("familiar", "word"), ("two", "word"),
           ("familiar", "order"), ("single", "order"), ("two", "order")]
TESTS = {"repeated":"R", "extra":"E", "joint":"J"}
BASE = "target-pairs/{familiar,two,single}/{word,order}/policies"


def num(x):
    return "$" + (format(x, "+d") if x else "0") + "$"


def span(x):
    return "$[" + str(x[0]) + "," + str(x[1]) + "]$"


def row(p, key):
    return p["own"]["rows"][key]


def labels(tag, match):
    return [LABELS[tag], "W" if match == "word" else "D"]


def complete(data):
    rows = []
    for tag, match in DESIGNS:
        p = data[tag][match]["policies"]
        if rows:
            rows.append(r"\midrule")
        for k, short in TESTS.items():
            v = row(p, k)
            lo = p["own"]["free"]["bounds"]
            drops = [p["own"][b]["drops"][k+".Q"] for b in ("fixed", "free")]
            rows.append([*(labels(tag, match) if short == "R" else ["", ""]), short,
                         v["groups"], v["G"], *(v[q] for q in ("MP", "CP", "MQ", "CQ")),
                         *(num(v[q]) for q in "PQX"), *(span(lo[k+"."+q]) for q in "PQX"),
                         *drops])
    emit("target-criteria", "lcc"+"r"*14,
         [r"& & & & & \multicolumn{2}{c}{At P} & \multicolumn{2}{c}{At Q} & \multicolumn{3}{c}{Net successes} & \multicolumn{3}{c}{Free grades} & \multicolumn{2}{c}{Drop} \\",
          r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-12}\cmidrule(lr){13-15}\cmidrule(lr){16-17}",
          r"Panel & By & Set & Pairs & $n$ & M & C & M & C & PP & QQ & QP & PP & QQ & QP & Obs. & Free \\"],
         rows, [BASE+"/own/{rows,free,fixed}"], 3.55, "footnotesize", 1.085)


def versions(data):
    rows = []
    shown = [("all", "All"), ("shared", "Both"), ("only", "Only"),
             ("other00", "Other 00"), ("other10", "Other 10"), ("other11", "Other 11")]
    for side, text in (("A", "With"), ("B", "Without"), ("pooled", "Together")):
        if rows:
            rows.append(r"\midrule")
        tests = shown if side != "pooled" else [("other_right","Other B right"),("other_wrong","Other B wrong")]
        for i, (test, label) in enumerate(tests):
            line = [text if not i else "", label]
            for tag in ("familiar", "two"):
                p = data[tag]["word"]["policies"]["own"]
                key = side+"_"+test
                v = p["rows"][key]
                line.extend([v["groups"], v["G"], *(num(v[q]) for q in "PQX"),
                             *(span(p["free"]["bounds"][key+"."+q]) for q in "QX")])
            rows.append(line)
    head = r" & Pairs & $n$ & PP & QQ & QP & QQ free & QP free"
    emit("target-versions", "ll"+"r"*14,
         [r"& & \multicolumn{7}{c}{Familiar} & \multicolumn{7}{c}{Two cues} \\",
          r"\cmidrule(lr){3-9}\cmidrule(lr){10-16}",
          r"Prompt & Gains"+head+head+r" \\"],
         rows, [BASE+"/own/rows/*", BASE+"/own/free/bounds/*"], 3.65, "footnotesize", 1.08)


def routes(data):
    rows, bounds = [], []
    for tag, match in DESIGNS:
        block = data[tag][match]
        p = block["policies"]
        v = block["previews"]
        assert set(v["both_gain_choices"]) == {"11"}
        assert v["both_gain_choices"]["11"] == row(p,"repeated")["G"]
        line = labels(tag, match)+[p["own"]["matches"]]
        line.extend(v["choices"].get(code,0) for code in ("11","10","01","00"))
        for policy in ("first", "second"):
            x = p[policy]["rows"]["repeated"]
            line.extend([x["G"], *(num(x[m]) for m in "PQX")])
        rows.append(line)
        ranges = p["either"]["free"]["bounds"]
        bounds.append([*labels(tag, match), *(span(ranges[key+"."+q]) for key in TESTS for q in "GQX")])
    bit = r" & $n$ & PP & QQ & QP"
    emit("target-replay", "lc"+"r"*13,
         [r"& & & \multicolumn{4}{c}{Prediction correct} & \multicolumn{4}{c}{First prediction for both} & \multicolumn{4}{c}{Second prediction for both} \\",
          r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}\cmidrule(lr){12-15}",
          r"Panel & By & Matches & 11 & 10 & 01 & 00"+bit+bit+r" \\"],
         rows, [BASE+"/{first,second}/rows/repeated","target-pairs/*/*/previews"], 5.0,"small",1.08)
    emit("target-ranges", "lc"+"r"*9,
         [r"& & \multicolumn{3}{c}{Repeated} & \multicolumn{3}{c}{Extra} & \multicolumn{3}{c}{Joint} \\",
          r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
          r"Panel & By"+r" & $n$ & QQ & QP"*3+r" \\"],
         bounds, [BASE+"/either/free/bounds"], 4.5,"small",1.08)


def crossing(data, audit):
    rows = []
    for tag in ("familiar", "two"):
        for policy, label in (("own", "Own"), ("display", "Display"), ("photo", "Photo")):
            panel = audit[tag][policy]
            row_ = [LABELS[tag] if policy=="own" else "",label,panel["squares"],panel["choices"]["1"]]
            if policy in ("own", "display"):
                direct = data[tag]["cross"]["own" if policy=="own" else "either"]
                for kind in ("repeated", "joint"):
                    assert direct["free"][kind+".Q"] == panel["free"]["bounds"][kind]
            for mode in ("fixed", "free"):
                r = panel[mode]
                roots = ["--","--"] if r["roots"] is None else ["$"+v["root"]+"$" for v in r["roots"]]
                row_.extend([*(span(r["bounds"][v]) for v in ("repeated","joint")), *roots])
            row_.extend([panel["free"]["delete"][v] for v in ("repeated","joint")])
            rows.append(row_)
        if tag=="familiar":
            rows.append(r"\midrule")
    head = r" & R & J & First & Last"
    emit("target-crossing", "ll"+"r"*12,
         [r"& & & & \multicolumn{4}{c}{Recorded grades} & \multicolumn{4}{c}{Free grades} & \multicolumn{2}{c}{Drop} \\",
          r"\cmidrule(lr){5-8}\cmidrule(lr){9-12}\cmidrule(lr){13-14}",
          r"Panel & Choice & Targets & One"+head+head+r" & R & J \\"],
         rows, ["target-crossing/{familiar,two}/*","target-pairs/*/cross"], 4.4,"footnotesize",1.09)


if __name__ == "__main__":
    d = load("target-pairs")
    complete(d)
    versions(d)
    routes(d)
    crossing(d, load("target-crossing"))
    assert len(LOCATORS)==5
    write("target-tables", LOCATORS)
