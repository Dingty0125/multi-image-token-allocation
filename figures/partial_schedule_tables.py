"""P score margins of the opener reader at fixed final sums and start."""
from fractions import Fraction
from main_tables import emit, LOCATORS
from series import load, write


def margin(case, name):
    x = case["P_margins"][name]
    assert abs(x) > .0005
    return f"${x:+.4f}$"


if __name__ == "__main__":
    data = load("partial-schedule")
    plain, keep = data["cases"]
    assert (plain["protect"], keep["protect"]) == (0, 1)
    assert data["order"] == "BMCO" and data["size"] == 288
    rows = []
    for x, y in zip(plain["table"], keep["table"], strict=True):
        assert x["P"] == y["P"] and x["Q"] == y["Q"] == "0101"
        assert x["rho"] == y["rho"]
        rows.append([str(100 * Fraction(x["rho"])) + r"\%",
                     *(margin(c, name) for c in (x, y) for name in "MC"),
                     "$" + x["P"] + "$"])
    emit("partial-schedule", "rrrrrc",
         [r"& \multicolumn{2}{c}{All partial rows} & \multicolumn{2}{c}{Keep first row} & \\",
          r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
          r"$\rho$ & M & C & M & C & Pass \\"],
         rows, ["partial-schedule/cases/*/table"], 2.6, "small", 1.08)
    write("partial-schedule-tables", LOCATORS)
