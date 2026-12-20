"""Fixed coefficient sum in the 186-pair CORD replication. Panels share the same scale."""
from fractions import Fraction
from matplotlib.patches import Rectangle
from rerun.programs.fraction_design import NAMES,widths,schedule
from .style import args,save,plt,marker,lines,INK,MUTED,MARKS,GRID
import math

N=384
K=widths(N)
LEVELS=('f1','f2','f3','n4')


def fractions(key,k):
    spec=schedule(N,k)
    answer=spec['lookup']['fixed'][0][key]
    row,q,r=spec['outputs'][answer]
    num=spec['sizes'][row]
    assert q+r==N and 0<num<k
    return Fraction(num,k),Fraction(q,N)


def legend(panel,out):
    panel.set(xlim=(0,164),ylim=(0,120))
    panel.set_axis_off()
    panel.text(0,112,'Rule',weight='bold',va='center')
    panel.text(72,112,'Sites',weight='bold',ha='center',va='center')
    panel.text(137,112,'Coefficients',weight='bold',ha='center',va='center')
    panel.hlines([102,18],0,164,color=GRID,lw=.75)
    for j,key in enumerate(NAMES):
        y=91-j*20
        panel.text(3,y,key,weight='bold',va='center',color=MARKS[key][1])
        marker(panel,[16,26,36],[y]*3,key,markevery=[1])
        split=fractions(key,K[0])
        assert all(fractions(key,k)==split for k in K)
        out[key]=[str(v) for v in split]
        for i,(x,p) in enumerate(zip([47,112],split,strict=True)):
            col=INK
            panel.text(x,y,str(p),ha='left',va='center')
            edge=x+16
            if i==0:
                for a in range(8):
                    panel.add_patch(Rectangle((edge+4.4*a,y-3),3.3,6,lw=.45,
                                             edgecolor=col,facecolor=col if a<8*p else 'white'))
            else:
                panel.add_patch(Rectangle((edge,y-3),34,6,ec=col,fc='white',lw=.45))
                panel.add_patch(Rectangle((edge,y-3),34*float(p),6,ec='none',fc=col))
    panel.text(82,6,'Share assigned to the selected image',ha='center',color=MUTED,va='center')


def plot(ax,r,which,out):
    lines(ax,'h',[20,40,60,80],False)
    ax.set(xlim=(74,404),ylim=(18,82),xticks=K)
    ax.spines['bottom'].set_visible(False)
    ax.set_xlabel('Retained sites',labelpad=3)
    for j,key in enumerate('BOCM'):
        values=[100*r['means'][lvl][key] for lvl in LEVELS]
        assert min(values)>=18 and max(values)<=82
        if key in 'CM':
            marker(ax,K,values,key,zorder=4+j)
        else:
            marker(ax,K,values,key,zorder=3)
        out[which+'.'+key]=values
    for k,level in zip([0,-1],['f1','n4'],strict=True):
        d=out[which+'.M'][k]-out[which+'.C'][k]
        assert math.isclose(d,r['contrasts']['scores'][level+'.M-C']['est']*100)
    ax.text(.05,.88,which,fontsize=10,weight='bold',transform=ax.transAxes,va='center')


def main():
    data,directory,digest=args(__doc__)
    assert data['preview']['rktrain3']['requests']==1488
    fig=plt.figure(figsize=(6.95,1.88))
    records={}
    legend(fig.add_axes([.006,.037,.301,.947]),records)
    for i,m in enumerate('37'):
        ax=fig.add_axes([.402+i*.331,.217,.257,.724])
        plot(ax,data['receipts']['rktrain'+m],m+'B',records)
        if not i:
            ax.set_ylabel('Amount accuracy (%)',labelpad=2)
    save(fig,directory/'retention',records,digest)


if __name__=='__main__':
    main()
