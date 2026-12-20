"""Selection after a tied greedy prefix and descriptive mean area on 372 receipts."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from matplotlib.patches import Rectangle,Circle
from matplotlib.colors import LinearSegmentedColormap
from .style import save,plt,INK,GRID,MUTED,C,M
from analysis import area

FIXED='#485763'
ACCENT='#007D80'
ORANGE='#B9410D'
PALE='#F1F4F5'


def values(path):
    x=area.load(path)
    out=area.report(x)['192']
    n=x['images']
    t=x['summaries']['192']
    p=x['prefix']
    extra=[j for j,v in enumerate(t['G']['selected']) if v and j not in p]
    positive=[j for j,v in enumerate(x['area']) if v>0]
    assert len(extra)==69 and len(p)==123 and max(extra)<min(positive)
    assert max(extra)==106 and min(positive)==137
    assert all(z==n or z==0 for a in ('G','J') for z in t[a]['selected'])
    bars={key:[100*s['donor'],100*s['own']] for key,s in out['observed'].items()}
    assert all(abs(bars[k][0]-bars[k][1])<1e-10 for k in ('G','J'))
    return dict(images=n,fixed=p,frequency={k:[v/n for v in t[k]['selected']] for k in ('G','J','A3')},
                bars=bars,weight=[v/n for v in x['area']],last_extra=max(extra),first_annotated=min(positive))


def draw(t):
    fig=plt.figure(figsize=(7.03,2.18),dpi=170)
    def label(x,y,text,**kw):
        return fig.text(x,y,text,ha=kw.pop('align','center'),va='center',**kw)
    label(.009,.932,'(a)  Same 123 sites, different next 69',fontsize=10.1,weight='bold',align='left')
    label(.520,.932,'(b)  Mean total-price area retained',fontsize=10.1,weight='bold',align='left')
    ordered=('G','J','A3','area')
    extra=LinearSegmentedColormap.from_list('ex',[PALE,'#8ECCCC',ACCENT])
    heat=LinearSegmentedColormap.from_list('area',['#FBF4EF','#F1AD75',ORANGE])
    width=.102
    bottom=.219
    height=width*(7.03/2.18)*1.5
    for i,key in enumerate(ordered):
        left=.012+.123*i
        label(left+width/2,.793,['Linear','Hash','3B saliency','Amount'][i],fontsize=8.75,weight='bold')
        ax=fig.add_axes((left,bottom,width,height))
        ax.set_xlim(0,16);ax.set_ylim(24,0);ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.45)
        for j in range(384):
            y,x=divmod(j,16)
            if key=='area':face=heat((t['weight'][j]/max(t['weight']))**.5)
            elif j in t['fixed']:
                ax.add_patch(Circle((x+.5,y+.5),.36,facecolor=FIXED,edgecolor='none',lw=0))
                continue
            else:face=extra(t['frequency'][key][j])
            ax.add_patch(Rectangle((x,y),1,1,facecolor=face,edgecolor='white',lw=.13))
    fig.add_artist(plt.Line2D([.021],[.087],transform=fig.transFigure,lw=0,marker='o',ms=4.4,
                             mew=0.,mec=FIXED,mfc=FIXED))
    label(.034,.086,'Fixed',align='left',fontsize=8.2)
    label(.139,.086,'Added',align='center',fontsize=8.2)
    label(.202,.086,'0',align='right',fontsize=8)
    for i in range(48):
        fig.add_artist(Rectangle((.209+.077*i/48,.068),.078/48,.037,transform=fig.transFigure,
                                 facecolor=extra(i/47),lw=0))
    label(.295,.086,'100%',align='left',fontsize=8)
    fig.add_artist(Rectangle((.373,.068),.012,.037,transform=fig.transFigure,facecolor=ORANGE,lw=0))
    label(.391,.086,'Area',align='left',fontsize=8.2)
    fig.add_artist(plt.Line2D([.497,.497],[.05,.968],lw=.52,color=GRID,transform=fig.transFigure))
    plot=fig.add_axes([.655,.19,.31,.525])
    plot.set_xlim(0,100);plot.set_ylim(-.5,3.5)
    plot.spines['left'].set_visible(False)
    plot.set_xticks([0,25,50,75,100],['0','25','50','75','100%'])
    plot.grid(axis='x',color=GRID,ls=(0,(3,2)),lw=.55)
    plot.set_yticks([3,2,1,0],['Linear','Hash','3B saliency','7B saliency'])
    plot.tick_params(axis='y',pad=6,labelsize=8.6)
    plot.tick_params(axis='x',pad=4,labelsize=8.35)
    for y,key in zip((3,2,1,0),('G','J','A3','A7'),strict=True):
        a,b=t['bars'][key]
        switched=key.startswith('A')
        if switched:
            plot.plot([a,b],[y,y],lw=1.65,color='#76AAAD',zorder=3)
            plot.plot(a,y,'o',color=ACCENT,ms=4.8,mfc='white',mew=1.1,zorder=4)
            plot.text(a-3.7,y,f'{a:.1f}',ha='right',va='center',fontsize=8.6,color=MUTED,
                      bbox=dict(facecolor='white',edgecolor='none',pad=.1))
        plot.plot(b,y,'o',color=ACCENT if switched else FIXED,ms=5.4,mew=0,zorder=4)
        plot.text(b+3.8,y,f'{b:.1f}',ha='left',va='center',color=INK,weight='bold',fontsize=8.6,
                  bbox=dict(facecolor='white',edgecolor='none',pad=.1))
    for x,color,name in [(.539,'white','Reassigned'),(.701,ACCENT,'Original'),(.837,FIXED,'Identical')]:
        fig.add_artist(plt.Line2D([x],[.801],transform=fig.transFigure,lw=0,marker='o',ms=4.5,
                                 mew=1.,mec=ACCENT if color=='white' else color,mfc=color))
        label(x+.016,.801,name,align='left',color=INK,fontsize=8.4)
    return fig


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--data',type=Path,default=area.DATA)
    opt=p.parse_args()
    record=values(opt.data)
    opt.directory.mkdir(exist_ok=True,parents=True)
    save(draw(record),opt.directory/'tie_area',record,sha256(opt.data.read_bytes()).hexdigest())
