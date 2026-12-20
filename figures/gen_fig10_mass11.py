"""All eleven settings are measured. The final open marker uses the answer."""
from paper_plot_style import canvas, line, label, export, load, INK, BLUE, RUST, FADE
from matplotlib.patches import Rectangle

MASS=(0,9,18,36,72,144,216,252,270,279,288)
KEYS=tuple(map(str,MASS))+("101","111","maximum")
X=[44+30*i for i in range(11)]+[386,416,472]


def panel(ax,values,metric,top,total,title):
    """Dot strips with a zero baseline. Marker labels are counts."""
    item=[values[k+"."+metric][0] for k in KEYS]
    assert all(0<=v<=total for v in item)
    assert max(item[:11])<=item[-1]
    h=66
    label(ax,1,top-17,title,10.5,bold=True,ha="left")
    for at in (0,total//2,total):
        pos=top+h*(1-at/total)
        line(ax,27,492,pos,"#A6B4BE" if at==0 else "#CED8DE",.55)
        label(ax,22,pos,at,8.5,ha="right",color=FADE)
    for j,(x,c) in enumerate(zip(X,item,strict=True)):
        y=top+h*(1-c/total)
        color=BLUE if j<11 else RUST if j<13 else INK
        marker="o" if j<11 else "s" if j<13 else "D"
        if c:
            ax.plot([x,x],[top+h,y],lw=.9,color=color,alpha=.55)
        ax.plot([x],[y],marker,ms=5,mew=1.05,mec=color,mfc=color if j<13 else "white")
        label(ax,x,y-8,c,9.25,bold=(j in (7,11)),color=color)


def draw(data):
    d=data["panels"]["evaluation"]
    assert d["meta"]["pairs"]==557 and d["meta"]["requests"]==3132
    values=d["frozen"]
    assert values["gain"][0]==391
    fig,ax=canvas(242)
    ax.add_patch(Rectangle((X[7]-13,17),26,206,facecolor="#E4F0F5",edgecolor="none",zorder=-5))
    for x in (365,438):
        ax.plot([x,x],[0,237],lw=.65,color="#BAC8D1")
    label(ax,194,6,"Equal split    /    nominal suffix sum on the predicted image",10.25,bold=True,color=BLUE)
    label(ax,401,6,"Other sites",10,bold=True,color=RUST)
    label(ax,468,6,"Hindsight",10,bold=True)
    for x,k in zip(X,(*MASS,"101","111","Any"),strict=True):
        color=BLUE if x<365 else RUST if x<438 else INK
        for y in (22,232):
            label(ax,x,y,k,9.75,bold=True,color=color)
    panel(ax,values,"hits",54,3132,"A    Correct answers on all 3,132 evaluation requests")
    panel(ax,values,"kept",153,391,"B    Corrections kept on the 391 gains of 111")
    export(fig,"suffix-menu")


if __name__=="__main__":draw(load("mass11"))
