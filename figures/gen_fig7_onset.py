"""Changing the prefix rule reverses the slope with respect to site counts."""
from fractions import Fraction as F
import sys

from series import HERE, write
from paper_plot_style import canvas, label, export, INK, BLUE, RUST, RULE, WIDTH

sys.path.insert(0, str(HERE.parent/'reproduction'))
from analysis.onset_order import classifier, response
from analysis.onset_exact import explicit


def source():
    alpha,beta=classifier(4,7)
    out={}
    for s in (4,7):
        rows={}
        for t in ("P","Q"):
            scores=[]
            for k in range(4,8):
                value=response(k,s,t)
                physical=explicit(k,s,8,8,t)[0]*13
                assert physical==value
                scores.append(value-alpha*s-beta)
            assert all(scores)
            assert all((b>a)==(t=="P") for a,b in zip(scores,scores[1:]))
            rows[t]=[str(v) for v in scores]
        assert rows["P"][s-4]==rows["Q"][s-4]
        out[str(s)]=rows
    codes={t:"".join(str(int(F(out[str(s)][t][k-4])>0)) for k in (4,7) for s in (4,7)) for t in "PQ"}
    assert codes=={"P":"0011","Q":"0101"}
    return dict(k=[4,5,6,7],K=8,T=8,alpha=str(alpha),beta=str(beta),scores=out,success=codes)


def plot(data):
    H=186
    f,txt=canvas(H)
    for j,s in enumerate((4,7)):
        start=43+236*j
        label(txt,start+98,8,("Balanced weights  (4, 4)","Skewed weights  (7, 1)")[j],10.8,bold=True)
        ax=f.add_axes([start/WIDTH,47/H,201/WIDTH,118/H])
        ax.set_xlim(3.79,7.21)
        ax.set_ylim(-.44,.70)
        ax.set_xticks(data["k"],["4  ("+"BM"[j]+")","5","6","7  ("+"CO"[j]+")"])
        ticks=(-.4,-.2,0,.2,.4,.6)
        ax.set_yticks(ticks,[format(v,".1f").replace("-","−") if v else "0" for v in ticks])
        ax.tick_params(axis="both",labelsize=9.5,length=2.2,pad=2,width=.5)
        for y in ticks:
            ax.axhline(y,color=INK if y==0 else RULE,lw=.64 if y==0 else .3,alpha=1 if y==0 else .62)
        for t,color,style,mark in [("Q",RUST,(0,(3,2)),"o"),("P",BLUE,"-","s")]:
            vals=[float(F(v)) for v in data["scores"][str(s)][t]]
            ax.plot(data["k"],vals,color=color,ls=style,lw=1.25)
            ax.plot(data["k"],vals,ls="none",marker=mark,mec=color,mew=1,
                    mfc="white" if t=="Q" else color,ms=6.8 if t=="Q" else 3.3)
        if j==0:
            ax.text(4.72,.5,"C passes only under P.",size=9.8,weight="bold")
        else:
            ax.text(4.72,-.3,"M passes only under Q.",size=9.8,weight="bold")
    label(txt,7,81,"Answer logit",10,rotation=90)
    label(txt,260,159,"Sites on the first image",9.9)
    for x,t,w,color,style,mark in [(113,"P","Visual prefix",BLUE,"-","s"),(266,"Q","Question onward",RUST,(0,(3,2)),"o")]:
        txt.plot([x,x+21],[177,177],color=color,lw=1.25,ls=style)
        txt.plot(x+10.5,177,ls="none",marker=mark,ms=4.2 if t=="P" else 5,
                 mfc="white" if t=="Q" else color,mec=color,mew=1)
        label(txt,x+25,177.5,t+"    "+w,9.8,ha="left",color=INK)
    export(f,"onset")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    obj=source()
    write("onset-illustration",obj)
    plot(obj)
