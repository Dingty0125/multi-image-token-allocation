"""Count and coefficient contrasts under two visual encoding layouts."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from matplotlib.lines import Line2D
from .style import plt,INK,MUTED,GRID,M,C,save
from analysis import encoding as e

ROWS=[('saliency3','Saliency','3B'),('saliency7','Saliency','7B'),('spatial3','Coverage','3B')]
COLS=[('f1','96 sites',C),('n4','384 sites',M),('n4-f1','Change in gap',INK)]
PANEL=(-35,65)


def extract(root=None):
    folder=e.DATA if root is None else root/'encoding'
    cases=[]; digest=sha256()
    for key in e.NAMES:
        path=folder/(key+'.json.gz')
        digest.update(sha256(path.read_bytes()).digest())
        z=e.read(path)
        e.reconcile(z,root)
        cases.append(z)
    outcome=e.assess(e.matrix(cases,'score'),permutations=False)
    assert len(outcome['scores'])==45 and outcome['draws']==10000
    out={}
    for name,_,_ in ROWS:
        for layout in e.LAYOUTS:
            for width,_,_ in COLS:
                key='.'.join((name,layout,width))
                row=outcome['scores'][key]
                band=[100*row[v] for v in ('sim_lo','est','sim_hi')]
                assert PANEL[0]<band[0]<=band[1]<=band[2]<PANEL[1]
                out[key]=dict(count=row['net_count'],band=band)
    return out,digest.hexdigest()


def draw(values):
    fig=plt.figure(figsize=(7.03,2.22))
    # Reserve a common numeric margin at the end of each panel.
    for j,(width,label,color) in enumerate(COLS):
        ax=fig.add_axes([.224+j*.262,.192,.193,.641])
        ylim=(-.58,6.08)
        ax.set_ylim(*ylim)
        ax.set_xlim(*PANEL)
        ax.set_yticks([])
        ticks=(-30,0,30,60)
        ax.set_xticks(ticks)
        ax.tick_params(axis='x',labelsize=8.1,pad=1.84)
        ax.spines[['left','bottom']].set_visible(False)
        for x in ticks:
            ax.axvline(x,color=MUTED if x==0 else GRID,lw=.73 if x==0 else .42,zorder=0)
        ax.set_title(label,fontsize=9.4,fontweight='bold',pad=4.5)
        for i,(name,method,model) in enumerate(ROWS):
            top=5.5-i*2.31
            if j==0:
                mid=top-.445
                ax.text(-146,mid+.32,method,ha='left',va='center',fontweight='bold',fontsize=8.45)
                ax.text(-146,mid-.36,model,ha='left',va='center',color=MUTED,fontsize=8.1)
                if i:
                    yy=ax.get_position().y0+ax.get_position().height*(top+.705-ylim[0])/(ylim[1]-ylim[0])
                    fig.add_artist(Line2D([.012,.99],[yy,yy],color=GRID,linewidth=.5,
                                          transform=fig.transFigure,zorder=1))
            for k,layout in enumerate(e.LAYOUTS):
                y=top-k*.89
                if j==0:
                    ax.text(-44,y,layout.capitalize(),va='center',ha='right',fontsize=8.05)
                row=values['.'.join((name,layout,width))]
                lower,val,upper=row['band']
                ax.errorbar(val,y,xerr=[[val-lower],[upper-val]],marker='s' if k else 'o',
                            mfc=color if k else 'white',mec=color,ms=3.87 if k else 4.14,
                            color=color,linestyle='none',capsize=2.27,elinewidth=1.07,mew=1.05)
                ax.text(94,y,f'{val:+.1f}'.replace('-','−'),ha='right',va='center',
                        fontsize=8.18,color=color)
    fig.text(.01,.877,'Priority',fontsize=8.67,fontweight='bold',va='center')
    fig.text(.204,.877,'Encoding',fontsize=8.67,fontweight='bold',ha='right',va='center')
    fig.text(.52,.043,'M − C in receipt accuracy (percentage points)',fontsize=8.8,ha='center',va='center')
    return fig


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--data',type=Path)
    args=parser.parse_args()
    args.directory.mkdir(parents=True,exist_ok=True)
    values,source=extract(args.data)
    save(draw(values),args.directory/'encoding_controls',values,source)
