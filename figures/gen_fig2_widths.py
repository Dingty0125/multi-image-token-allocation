"""Show every measured H. The two schedules have the same last measurement."""
from series import SETS, READERS, SCHEDULES, write
from paper_plot_style import canvas,label,export,load,INK,FADE,RULE,BLUE,RUST,WIDTH


def make():
    doc=load("series")
    units=doc["units"]
    f,labels=canvas(244)
    names=["Photos","Receipts (test)","MP-DocVQA","Receipts (train)"]
    colors=[BLUE,RUST]
    ys=[-20,-10,0,10]
    xs=[12.5,25,37.5,50]
    left,width,gap=52,100,12
    for col,key in enumerate(SETS):
        x=left+col*(width+gap)
        u=units[key]
        label(labels,x+width/2,7,names[col],10.4,bold=True)
        unit="components" if key=="kdeval" else "pairs"
        label(labels,x+width/2,19,str(u["groups"])+" "+unit,9.1,color=FADE)
        for row,model in enumerate(READERS):
            y0=28+row*85
            h=77
            color=colors[row]
            marker=["o","^"][row]
            if col==0:
                label(labels,7,y0+h/2,model+"B",11.3,ha="center",color=color,bold=True,rotation=90)
            ax=f.add_axes([x/WIDTH,(244-y0-h)/244,width/WIDTH,h/244])
            ax.set_xlim(10.5,52.1)
            ax.set_ylim(-26,12.8)
            ax.set_xticks(xs, ["12.5","25","37.5","50"] if row==1 else [""]*4)
            ax.set_yticks(ys, [str(y).replace("-","−") for y in ys] if col==0 else [""]*4)
            ax.tick_params(axis="both",labelsize=8.8,length=2.1,width=.52,pad=2.1,color=FADE)
            ax.tick_params(axis="y",length=2.1 if col==0 else 0)
            for y in ys:
                ax.axhline(y,color=FADE if y==0 else RULE,lw=.68 if y==0 else .32,alpha=.88 if y==0 else .44,zorder=0)
            traces=[]
            for mode in SCHEDULES:
                tag=key+model+"."+mode
                points=doc["series"]["score"][tag]
                traces.append([t["on_gains"]*100 for t in points])
                assert [100*t["width"]/(2*u["sites_per_image"]) for t in points]==xs
            assert traces[0][-1]==traces[1][-1]
            for fixed,curve in zip([True,False],traces):
                ax.plot(xs,curve,color=color,ls=(0,(3,2)) if fixed else "-",lw=1.05,zorder=1)
            ax.plot(xs[:-1],traces[0][:-1],ls="none",marker=marker,mfc="white",mec=color,ms=5.5,mew=.92,zorder=2)
            ax.plot(xs[:-1],traces[1][:-1],ls="none",marker=marker,mfc=color,mec=color,ms=3.1,mew=.45,zorder=3)
            ax.plot(xs[-1],traces[0][-1],ls="none",marker="D",mfc=color,mec=color,ms=4.1,mew=.48,zorder=4)
    label(labels,22.5,109,"Signed recovery H (points)",9.9,rotation=90)
    label(labels,268,212,"Visual sites retained (% of the two images)",9.8)
    for start,fixed,word in [(78,False,"Native sum"),(204,True,"Fixed sum")]:
        labels.plot([start,start+25],[233,233],color=INK,ls=(0,(3,2)) if fixed else "-",lw=1.02)
        label(labels,start+30,233.6,word,9.65,ha="left")
    labels.plot(325,233,marker="D",mfc=INK,mec=INK,ms=4.1)
    label(labels,334,233.6,"Shared endpoint",9.65,ha="left")
    export(f,"widths")


if __name__=="__main__":
    make()
