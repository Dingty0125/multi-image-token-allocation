"""Shared page geometry in PDF points. Relative paths work from any directory."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from series import load, HERE

INK = "#172534"
FADE = "#415360"
RULE = "#95A2A9"
BLUE = "#065D8B"
RUST = "#AE4512"
WIDTH = 6.875 * 72
plt.rcParams.update({
    "font.family":"STIXGeneral", "font.size":10, "mathtext.fontset":"stix",
    "figure.dpi":144, "savefig.dpi":300, "text.color":INK, "axes.labelcolor":INK,
    "axes.edgecolor":RULE, "axes.linewidth":0.55, "axes.unicode_minus":True,
    "pdf.fonttype":42, "ps.fonttype":42, "pdf.compression":6, "svg.fonttype":"none",
    "svg.hashsalt":"matched-visual-controls", "xtick.color":INK, "ytick.color":INK,
    "lines.solid_capstyle":"round", "lines.dash_capstyle":"butt",
    "axes.spines.top":False, "axes.spines.right":False
})


def canvas(height):
    f = plt.figure(figsize=(WIDTH/72, height/72))
    textlayer = f.add_axes([0,0,1,1],zorder=5)
    textlayer.set(xlim=(0,WIDTH),ylim=(height,0))
    textlayer.axis("off")
    return f,textlayer


def label(ax,x,y,text,size=10,ha="center",bold=False,color=INK,**kw):
    return ax.text(x,y,str(text),size=size,color=color,va="center",ha=ha,
                   weight="bold" if bold else "normal",**kw)


def line(ax,x1,x2,y,color=RULE,lw=0.6):
    ax.plot([x1,x2],[y,y],color=color,lw=lw,solid_capstyle="butt")


def export(fig,name):
    # All labels must fit without the post-hoc automatic box expansion of bbox_inches=tight.
    fig.canvas.draw()
    region = fig.bbox
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text() or t.get_alpha()==0:
            continue
        r=t.get_window_extent()
        assert r.xmin>=region.xmin-1 and r.xmax<=region.xmax+1 and r.ymin>=region.ymin-1 and r.ymax<=region.ymax+1,(name,t.get_text(),r)
    fig.savefig(HERE/(name+".pdf"),metadata={"CreationDate":None,"ModDate":None,"Creator":"Matplotlib"})
    fig.savefig(HERE/(name+".svg"),metadata={"Date":None})
    plt.close(fig)
    print("Rendered",name)
