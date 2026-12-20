"""Two pairings of one target. Only the right-hand panel is measured."""
from fractions import Fraction as F
from paper_plot_style import canvas, line, label, export, load, INK, BLUE, RUST, FADE


def stroke(ax, x0, y0, x1, y1, color, dash=False, width=1.6):
    kw = {"linestyle": (0,(3, 2))} if dash else {}
    ax.plot([x0, x1], [y0, y1], lw=width, color=color, **kw)


def design(ax):
    label(ax, 1, 8, "A   Four requests for one photo", 10.6, bold=True, ha="left")
    label(ax, 1, 28, "Target slot", 9.4, ha="left", color=FADE)
    for x, word in ((97, "With cup"), (169, "Without kite")):
        label(ax, x, 28, word, 9.4, bold=True)
    for y, text in ((48, "First"), (85, "Second")):
        label(ax, 1, y, text, 9.6, ha="left")
        stroke(ax, 97, y, 169, y, RUST, dash=True, width=1.9)
    for x in (97, 169):
        stroke(ax, x, 48, x, 85, BLUE, width=1.8)
    for j, (x, y) in enumerate(((97, 48), (169, 48), (97, 85), (169, 85))):
        ax.plot([x], [y], "o", ms=14, color="white", mec=INK, mew=.85)
        label(ax, x, y+.45, str(j), 9.4, bold=True)
    for y, name, color, dash in ((109, "W   Change the description", RUST, True),
                                  (125, "D   Swap the photo order", BLUE, False)):
        stroke(ax, 2, y, 27, y, color, dash, 1.9)
        label(ax, 34, y, name, 9.5, ha="left", color=color, bold=True)


def curves(ax):
    label(ax, 223, 8, "B   M minus C at the question start", 10.6, bold=True, ha="left")
    row = load("target-pairs")["two"]
    data = []
    for k in ("word", "order"):
        z = row[k]["policies"]["own"]
        a, b = (z["rows"][key]["Q"] for key in ("repeated", "joint"))
        data.append((a, b))
        assert z["matches"] == 904 and b == a+z["rows"]["extra"]["Q"]
    (wa, wb), (da, db) = data
    root = F(da-wa, da-wa-db+wb)
    assert F(load("target-crossing")["two"]["own"]["fixed"]["roots"][0]["root"]) == root
    ax0, ax1 = 262, 447
    x = lambda z: ax0+(ax1-ax0)*float(z)
    y = lambda v: 98-float(v)*1.03
    for v in (0, 20, 40, 60):
        line(ax, ax0, ax1, y(v), FADE if not v else "#CBD4DB", .65 if not v else .5)
        label(ax, ax0-7, y(v)+.25, v, 8.75, ha="right", color=FADE)
    for (a, b), name, color, dash, m in zip(data, ("W","D"), (RUST, BLUE), (True, False), ("o","s")):
        stroke(ax,x(0),y(a),x(1),y(b),color,dash,1.8)
        for dx, v in ((0, a), (1, b)):
            ax.plot([x(dx)], [y(v)], marker=m, ms=5.2, mec=color, mfc=color, ls="none")
        label(ax, x(1)+6, y(b)+.3, f"{name}  {b:+d}", 9.6, ha="left", color=color, bold=True)
        label(ax, x(0)+7, y(a)+(-16 if name=="D" else 5),
              f"{name}  {a:+d}".replace("-", "−"), 9.6, ha="left", color=color, bold=True)
    cross_y=y(wa+root*(wb-wa))
    stroke(ax,x(root),cross_y+2,x(root),111,FADE,True,.7)
    ax.plot([x(root)],[cross_y],"o",ms=4.4,mec=INK,mfc="white",mew=1.0)
    label(ax, x(root), 117, str(root), 9.5, bold=True)
    for dx, wording in ((0, "Repeated errors"), (1, "Joint task")):
        label(ax, x(dx), 117, dx, 9.2)
        label(ax, x(dx), 130, wording, 9.2, color=FADE)
    label(ax, x(root), 130, "Weight on extras", 9.2, color=FADE)


if __name__ == "__main__":
    fig, axs = canvas(137)
    design(axs)
    stroke(axs, 207, 1, 207, 135, "#A7B5C1", width=.65)
    curves(axs)
    export(fig, "target-pairs")
