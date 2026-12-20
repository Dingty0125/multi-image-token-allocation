"""Show the four interventions and the composition of the evaluation accuracy difference."""
from fractions import Fraction
from paper_plot_style import canvas, line, label, export, load, INK, BLUE, RUST, FADE, WIDTH
from series import write


def pair(a,b):
    return str(a)+", "+str(b)


def marker(ax,x,y,preferred):
    ax.plot(x,y,marker="s" if preferred else "o",ls="none",ms=4.25 if preferred else 4.4,
            markeredgewidth=.8,markeredgecolor=INK,markerfacecolor=INK if preferred else "white")


def error_partition():
    """Keep minus 101. Regrade marked calls and recalculate membership jointly."""
    block=load("baseline-errors")["panels"]["evaluation"]
    which=("gain","both_wrong","correct","all")
    rows=[]
    for label,key in zip(("Gains","Both miss","B right","All"),which,strict=True):
        n=block["n"][key]
        keep,ref=(block["hits"][k][key] for k in ("keep","101"))
        u=block["contrasts"]["keep"][key]
        assert keep-ref==u["net"] and u["low"]<=u["net"]<=u["high"]
        rows.append([label,n,keep,ref,keep-ref,u["low"],u["high"]])
    assert all(sum(r[j] for r in rows[:3])==rows[-1][j] for j in range(1,5))
    return rows


def combined(rows):
    """The new corner in the matched comparison has both changes."""
    newer=load("matched-s")["panels"]["evaluation"]
    items=[]
    for row,m in zip(rows,("gain","both_wrong","correct","all"),strict=True):
        assert row[1:4]==[newer["n"][m],newer["hits"]["Keep"][m],newer["hits"]["101"][m]]
        items.append(newer["hits"]["X"][m])
    assert sum(items[:3])==items[3]
    return items


def draw_partition(ax,rows,extra):
    """A common linear scale for the four signed differences and their grading ranges."""
    start=243
    x=lambda v:400.7+.331*v
    line(ax,start,WIDTH-1,1.,INK,.92)
    line(ax,start,WIDTH-1,15.)
    line(ax,start,WIDTH-1,84.5)
    ax.plot([467]*2,[1.6,109.5],color='#B3BDC4',lw=.5)
    line(ax,start,WIDTH-1,121.5,INK,.92)
    label(ax,245,8,"Photos",9.9,bold=True,ha="left")
    for col,word in ((313,"Cases"),(339,"Keep"),(365,"101"),(462,"Net"),(492,"X")):
        label(ax,col,8,word,9.7,bold=True,ha="right")
    for val in (-50,0,100):
        ax.plot([x(val),x(val)],[15,109.5],color=INK if val==0 else "#D7DDE1",lw=.66 if val==0 else .45)
        label(ax,x(val),8,str(val).replace("-","−"),8.9,color=FADE)
    for y,(tag,n,k,c,delta,low,high),v in zip((26.5,49,72,97),rows,extra,strict=True):
        assert x(low)>=370 and x(high)<=439
        label(ax,245,y,tag,9.55,ha="left",bold=tag=="All")
        for col,num in zip((313,339,365,492),(n,k,c,v),strict=True):
            label(ax,col,y,f"{num:,}",9.55,ha="right")
        robust=low>0 or high<0
        color=(BLUE if delta>0 else RUST) if robust else FADE
        line(ax,x(low),x(high),y-.45,color,1.1)
        for lim in (low,high):
            ax.plot([x(lim)]*2,[y-2.9,y+2],color=color,lw=.9)
        ax.plot(x(delta),y-.45,marker="D" if robust else "o",ms=4.4,ls="none",
                markeredgewidth=1.,markeredgecolor=color,markerfacecolor=color if robust else "white")
        label(ax,462,y,f"{delta:+d}".replace("-","−"),10.75,ha="right",bold=True,color=color)
    line(ax,start,WIDTH-1,109.5)
    label(ax,245,115.5,"Keep minus 101",9.6,bold=True,ha="left")
    label(ax,492,115.5,"Whiskers vary flagged grades",9.2,color=FADE,ha="right")


def settings(example):
    """Use eighths for counts and assigned sums. The two basic controls start at Q."""
    output=[]
    for tag,k,u,s in (("B",4,4,4),("M (Q)",4,4,7),("C (Q)",7,7,4),("O",7,7,7),
                      ("Keep",4,4,8),("101",7,4,7),("X",7,4,8),("Z",7,7,8),("Hard",8,8,8)):
        row=dict(arm=tag,counts=[k,8-k],prefix=[u,8-u],sums=[s,8-s])
        row["per_key"]=[str(Fraction(t,n)) if n else "–"
                        for t,n in zip(row["sums"],row["counts"],strict=True)]
        assert k<8 or u==s==8
        output.append(row)
    for actual,basic in zip(output[:4],example,strict=True):
        assert actual["arm"][0]==basic["arm"]
        for key in ("counts","sums","per_key"):
            assert actual[key]==basic[key]
    return output


def draw_settings(ax,rows):
    line(ax,1,234,1.,INK,.92)
    line(ax,1,234,15.)
    line(ax,1,234,121.5,INK,.92)
    label(ax,4,8,"Rule",9.9,bold=True,ha="left")
    for x,h in [(69,"Sites"),(121,"Prefix"),(161,"Suffix"),(209,"Per key")]:
        label(ax,x,8,h,9.7,bold=True)
    for j,row in enumerate(rows):
        y=20.5+10.25*j+(2.1 if j>=4 else 0)
        label(ax,4,y,row["arm"],9.55,bold=True,ha="left")
        for p in range(8):
            marker(ax,69+(p-3.5)*6.75,y-.4,p<row["counts"][0])
        for col,field in ((121,"prefix"),(161,"sums"),(209,"per_key")):
            label(ax,col,y,pair(*row[field]),9.7)
    line(ax,1,234,57)
    line(ax,1,234,109.5)
    marker(ax,7,115,True)
    label(ax,14,115.5,"Predicted",9.25,ha="left")
    marker(ax,65,115,False)
    label(ax,72,115.5,"Partner",9.25,ha="left")
    label(ax,232,115.5,"Example with eight sites",9.25,ha="right",color=FADE)


def make():
    data=load("certificate")
    read=data["rows"][1]
    t=read["totals"]
    a,c,m,d=read["cells"]
    g=data["gains"]
    assert g==a+c+m+d and m-c==read["net"] and t["M"]-t["C"]==data["overall"]
    example=[]
    K=8
    for i,(tag,title) in enumerate(zip("BMCO",("Balanced","Reweight","New sites","Allocator"))):
        r=7*K//8 if tag in "CO" else K//2
        s=7*K//8 if tag in "MO" else K//2
        example.append(dict(arm=tag,title=title,counts=[r,K-r],sums=[s,K-s],
                            per_key=[str(Fraction(s,r)),str(Fraction(K-s,K-r))]))
    groups=[["All",data["requests"],t["M"],t["C"],data["overall"]],
            ["Gains",g,m+d,c+d,read["net"]]]
    detail=[["M only",m],["C only",c],["Both",d],["Neither",a]]
    main=load("photo-match")["panels"]["fmseen7"]["primary"]
    mat=main["matrix"]
    photogains=[]
    for tag,counts,field in (("From first site",list(map(sum,mat)),"P"),
                             ("From question",list(map(sum,zip(*mat))),"Q")):
        n=sum(counts)
        m1,c1=counts[2]+counts[3],counts[1]+counts[3]
        assert n==main["gain"] and m1-c1==main["counts"][field]
        assert (m1,c1)==tuple(main["recovered"][z+field] for z in ("M","C"))
        photogains.append([tag,n,m1,c1,m1-c1])
    # Pair the two starts in both directions on the very same gains.
    m1,c1=photogains[1][2],photogains[0][3]
    photogains.append(["Balanced prefix",main["gain"],m1,c1,m1-c1])
    m1,c1=photogains[0][2],photogains[1][3]
    photogains.append(["Skewed prefix",main["gain"],m1,c1,m1-c1])
    split=error_partition()
    extra=combined(split)
    policies=settings(example)
    write("display-one",dict(illustration=example,shown=groups,gain_cells=detail,photos=photogains,
                             partition=split,combined=extra,policies=policies))
    f,ax=canvas(123)
    draw_settings(ax,policies)
    draw_partition(ax,split,extra)
    export(f,"controls")


if __name__=="__main__":
    make()
