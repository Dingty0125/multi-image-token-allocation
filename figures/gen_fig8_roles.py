"""Which queries apply a key offset? Two exact readers with identical endpoint scores."""
import sys
from matplotlib.patches import Rectangle

from series import HERE,write
from paper_plot_style import canvas,export,label,line,INK,BLUE,FADE,RUST,RULE,WIDTH

sys.path.insert(0,str(HERE.parent/"reproduction"))
from analysis.role_witness import witness,MODES


def example():
    scores,bits=witness(8,4,7)
    # M keeps four sites on either image. Omit the opener that sees no visual keys.
    queries="vvvvddvvvvdq"
    matrices={}
    for mode in MODES:
        rows=[]
        visible=0
        for t in queries:
            visible+=int(t=="v")
            weighted=t=="q" or (t=="v" and mode in "PV") or (t=="d" and mode in "PD")
            rows.append(("+" if weighted else "o")*visible+"."*(8-visible))
        matrices[mode]=rows
        assert sum(v.count("+") for v in rows)==8+36*(mode in "PV")+16*(mode in "PD")
    scale=scores["other"]["V"][1]-scores["visual"]["V"][1]
    assert scale==1+max(abs(v) for row in scores["visual"].values() for v in row)
    for mode in MODES:
        same=scores["other"][mode]==scores["visual"][mode]
        assert same==(mode in "PQ")
    return dict(K=8,k=4,s=7,query=queries,positions=matrices,second_coefficient=str(scale),
                logits={k:{m:[str(x) for x in row] for m,row in a.items()} for k,a in scores.items()},
                answers=bits)


def plot(doc):
    fig,ax=canvas(177)
    step=6.35
    xs=(125,228,331,434)
    def dot(x,y,state,col):
        if state==".":return
        filled=state=="+"
        size=5.4 if filled else 4.85
        ax.add_patch(Rectangle((x-size/2,y-size/2),size,size,
                     fc=col if filled else "white",ec="none" if filled else "#687782",lw=.48))
    def center(i):return 32+i*step+(i>=4)*3+(i>=6)*3+(i>=10)*3+(i>=11)*4
    label(ax,0,6.6,"Query rows",10.2,ha="left",bold=True)
    label(ax,0,19,"in causal order",9.0,ha="left",color=FADE)
    for a,b,t in ((0,3,"Image 1"),(4,5,"Close 1, open 2"),(6,9,"Image 2"),(10,10,"Close 2"),(11,11,"Question")):
        y=(center(a)+center(b))/2
        label(ax,0,y,t,9.5,ha="left")
        if a!=b:
            ax.plot([71,74,74,71],[center(a)-2,center(a)-2,center(b)+2,center(b)+2],color=RULE,lw=.6)
    for x,mode,title in zip(xs,MODES,("Full prefix","Visual only","Delimiters only","Suffix only"),strict=True):
        label(ax,x,6.6,mode+"    "+title,10.2,bold=True)
        for a,t in ((-1,"1"),(1,"2")):
            j=x+a*(2*step+2)
            label(ax,j,18.8,"Keys "+t,8.65,color=FADE)
            line(ax,j-11.9,j+11.9,25)
        for i,(t,row) in enumerate(zip(doc["query"],doc["positions"][mode],strict=True)):
            for j,cell in enumerate(row):
                dot(x+(j-3.5)*step+(-2 if j<4 else 2),center(i),cell,{"v":BLUE,"d":RUST,"q":INK}[t])
    line(ax,0,WIDTH,122)
    for i,key in enumerate(("visual","other")):
        y=132+i*13.5
        label(ax,0,y,"Reader "+str(i+1),10,ha="left",bold=True)
        for x,mode in zip(xs,MODES,strict=True):
            pattern=doc["answers"][key][mode]
            correct={"0011":"C alone","0101":"M alone"}[pattern]
            label(ax,x,y,correct,10.2,bold=mode in "VD")
    line(ax,0,WIDTH,155)
    for x,text,mode in ((6,"Offset applied","+"),(111,"Visible without offset","o")):
        dot(x,167,mode,INK)
        label(ax,x+8,167,text,9.5,ha="left")
    label(ax,WIDTH-1,167,"Blank positions are causally masked.",9.5,ha="right",color=FADE)
    export(fig,"query-roles")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    ex=example()
    write("role-illustration",ex)
    plot(ex)
