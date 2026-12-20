"""Empirical whole-pair resampling, using precomputed integer frequencies."""
from fractions import Fraction as F

from main_tables import emit, LOCATORS
from series import load, write


def percentage(v, n):
    assert 0 <= v <= n
    if v == 0 or v == n:
        return "0" if v == 0 else "100"
    if 10000*v < n:
        return "$<0.01$"
    if 10000*(n-v) < n:
        return "$>99.99$"
    z = round(F(10000*v, n))
    return f"{z//100}.{z%100:02d}"


def cells(item, n):
    obs = item["recorded"]
    v = obs["observed"]
    s = ("$"+format(v, "+d")+"$") if v else "0"
    return [s, obs["radius"], percentage(item["upper"]["negative"], n),
            percentage(item["lower"]["positive"], n)]


def display(data):
    panels = data["panels"]
    labels = {"familiar": "Familiar", "single": "Single", "two": "Two cues"}
    designs = [("familiar", "word"), ("two", "word"), ("familiar", "order"),
               ("single", "order"), ("two", "order"), ("familiar", "linked"), ("two", "linked")]
    names = {"word": "W", "order": "D", "linked": r"D$-$W"}
    rows = []
    for tag, view in designs:
        panel = panels[tag]
        d = panel[view]
        if rows:
            rows.append(r"\midrule")
        for kind, letter in zip(("repeated", "extra", "joint"), ("R", "E", "J"), strict=True):
            line = [labels[tag], names[view]] if letter == "R" else ["", ""]
            line.append(letter)
            for p in ("P", "Q", "X"):
                key = kind+"."+p
                if key in d:
                    line.extend(cells(d[key], panel["total"]))
                else:
                    assert view == "linked" and p != "Q"
                    line.extend(["--"]*4)
            rows.append(line)
    header = r" & $s$ & $r$ & $p_-$ & $p_+$"
    emit("target-resampling", "lcc"+"r"*12,
         [r"& & & \multicolumn{4}{c}{PP} & \multicolumn{4}{c}{QQ} & \multicolumn{4}{c}{QP} \\",
          r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}\cmidrule(lr){12-15}",
          "Panel & By & Set"+header*3+r" \\"],
         rows, ["target-resampling/panels/*"], 3.35, "footnotesize", 1.08)


if __name__ == "__main__":
    display(load("target-resampling"))
    write("paired-bootstrap-tables", LOCATORS)
