"""How much direction-specific gain survives a change of question?"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from matplotlib.lines import Line2D
from .style import plt,INK,MUTED,GRID,M,C,save
from analysis import page_only as p, page_only_inputs as fixed, same_page_inputs as pages

MODELS={'3':'Qwen 3B','7':'Qwen 7B','s':'SmolVLM2'}
MENUS={'ratio':'336 / 48','one':'384 / 0'}
MARKS=[('best','s',C,'Best fixed page rule'),('other','o',M,'Borrowed question'),
       ('current','D',INK,'Current question')]
ROWS=(5.75,4.75,3.38,2.38,1.,0.)


def extract(root):
    data,decisions=fixed.read(root)
    z=p.calculate(data,decisions,'score',False)
    assert z['planned']==240 and z['draws']==10000
    src=sha256()
    for name in (fixed.FILE,pages.FILE):src.update(sha256((root/name).read_bytes()).digest())
    out={}
    for m in MODELS:
        for t in MENUS:
            key=m+'.'+t
            levels=z['eligible'][key]['levels']
            best=max(p.DIRECTIONS,key=lambda k:levels[k])
            bands=[z['scores'][key+'.'+k+'.borrowed'] for k in p.DIRECTIONS]
            band=[min(c[k] for c in bands) for k in ('sim_lo','est','sim_hi')]
            d={k:levels[k]-levels['coin'] for k in ('current','other')}
            d['best']=levels[best]-levels['coin']
            p.near(d['other']-d['best'],band[1])
            assert band[0]<=band[1]<=band[2]
            out[key]=dict(rule=best,gain={k:100*v for k,v in d.items()},gap=[x*100 for x in band],
                          levels={k:100*levels[k] for k in ('current','other','coin',best)})
    return out,src.hexdigest()


def draw(values):
    fig=plt.figure(figsize=(7.03,2.40),dpi=180)
    left=fig.add_axes([.217,.235,.354,.598])
    right=fig.add_axes([.625,.235,.302,.598])
    for ax,label,maxt in [(left,'ANLS gain over random choice',25),(right,'Borrowed − best fixed rule',25)]:
        ax.set_xlim(-.4,maxt+1.5)
        ax.set_ylim(-.6,6.35)
        ax.set_yticks([])
        ax.set_xticks(range(0,maxt+1,5))
        ax.tick_params(axis='x',labelsize=8.2,pad=2)
        for spine in ax.spines.values():spine.set_visible(False)
        for x in ax.get_xticks():ax.axvline(x,color=MUTED if not x else GRID,lw=.72 if not x else .5,zorder=0)
        ax.set_title(label,pad=6.3,fontsize=9.6,fontweight='bold')
    for y in (4.065,1.69):
        yp=left.get_position().y0+left.get_position().height*(y+.6)/6.95
        fig.add_artist(Line2D([.01,.985],[yp,yp],color=GRID,lw=.51,transform=fig.transFigure,zorder=1))
    for i,((k,v),y) in enumerate(zip(values.items(),ROWS,strict=True)):
        m,t=k.split('.')
        if not i%2:left.text(-15.8,y-.5,MODELS[m],ha='left',va='center',fontsize=8.9,fontweight='bold')
        left.text(-1.65,y,MENUS[t],ha='right',va='center',fontsize=8.2,color=MUTED)
        gain=v['gain']
        assert min(gain.values())>0 and max(gain.values())<25
        left.plot([min(gain.values()),max(gain.values())],[y,y],lw=1.25,color='#ABBAC1',zorder=1)
        for key,mark,color,_ in MARKS:
            left.plot(gain[key],y,marker=mark,ms=4.15 if key!='other' else 5.,
                      mec=color,mfc='white' if key=='other' else color,mew=1.02,zorder=2)
        lo,value,hi=v['gap']
        assert -.4<lo<=value<=hi<26.5
        right.errorbar(value,y,xerr=[[value-lo],[hi-value]],fmt='o',ms=4.4,mec=M,mfc='white',
                       mew=1.04,elinewidth=1.16,color=M,capsize=2.75,zorder=2)
        right.text(31.6,y,f'{value:+.1f}',ha='right',va='center',fontsize=8.5,color=INK)
    fig.text(.014,.886,'Reader',fontsize=8.75,ha='left',va='center',fontweight='bold')
    fig.text(.171,.886,'Sites',fontsize=8.75,ha='center',va='center',fontweight='bold')
    legend=[Line2D([],[],marker=mark,ms=4.9,mec=color,mfc='white' if key=='other' else color,
             mew=1.,linestyle='none',label=label) for key,mark,color,label in MARKS]
    fig.legend(handles=legend,ncol=3,bbox_to_anchor=(.5,.055),loc='center',handlelength=1,
               fontsize=8.6,columnspacing=2.,handletextpad=.43)
    return fig


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--data',type=Path,default=pages.DATA)
    opts=parser.parse_args()
    opts.directory.mkdir(parents=True,exist_ok=True)
    v,h=extract(opts.data)
    save(draw(v),opts.directory/'page_transfer',v,h)
