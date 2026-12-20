"""Fixed-total accuracy gaps under four ratios. Use one panel per recorded reader."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from math import ceil
from matplotlib.lines import Line2D
from analysis import strength, choices
from .style import plt,INK,GRID,MUTED,interval,save

COLORS=('#9C531F','#11647B')
MARKS=('o','D')
RATIOS=('5:3','3:1','7:1','15:1')
LEVELS=('f1','n4')


def extract(models,root=strength.DATA):
    values={}
    digest=sha256()
    picked=choices.decide()['rktrain3'][0]
    baseline=None
    for m in models:
        key='skytrain'+str(m)
        path=root/(key+'.json.gz')
        src=strength.read(path)
        assert src['name']==key
        digest.update(sha256(path.read_bytes()).digest())
        choices.compare(picked,src['examples'])
        ids=[tuple(r[k] for k in ('group','display','prompt','annotated','slot')) for r in src['examples']]
        if baseline is None:
            baseline=ids
        assert baseline==ids
        primary=strength.assess(src,'score',False,False)
        assert len(primary['simultaneous'])==20 and primary['draws']==10000
        panel={}
        for q,ratio in zip((10,12,14,15),RATIOS,strict=True):
            row={k:list(interval(primary['scores'][f'q{q}.D.{k}'])) for k in (*LEVELS,'n4-f1')}
            assert abs((row['n4'][1]-row['f1'][1])-row['n4-f1'][1])<1.e-9
            panel[ratio]=row
        values[str(m)]=panel
    return values,digest.hexdigest()


def draw(records):
    n=len(records)
    assert n in (1,2)
    width=3.55 if n==1 else 7.03
    fig=plt.figure(figsize=(width,2.35),dpi=175)
    spread=max(abs(x) for table in records.values() for row in table.values() for k in LEVELS for x in row[k])
    extent=max(40,10*ceil((spread+1)/10))
    for i,(m,table) in enumerate(records.items()):
        left=(i+.157)/n
        a=fig.add_axes([left,.249,.81/n,.596])
        a.set_xlim(-extent,extent)
        a.set_ylim(-.48,3.48)
        a.set_xticks(range(-extent,extent+1,20))
        a.tick_params(axis='x',pad=2,labelsize=8.1)
        a.set_yticks(range(3,-1,-1),RATIOS)
        a.tick_params(axis='y',pad=6,labelsize=9)
        for s in a.spines.values():s.set_visible(False)
        for x in a.get_xticks():
            a.axvline(x,color=MUTED if x==0 else GRID,lw=.9 if x==0 else .52,ls='-' if x==0 else ':',zorder=0)
        for y in [.5,1.5,2.5]:
            a.axhline(y,color=GRID,lw=.4,zorder=0)
        for y,ratio in zip(range(3,-1,-1),RATIOS,strict=True):
            row=table[ratio]
            for j,(e,col,mark) in enumerate(zip(LEVELS,COLORS,MARKS,strict=True)):
                lo,p,hi=row[e]
                assert -extent<lo<=p<=hi<extent
                ypos=y+.17-j*.34
                a.errorbar(p,ypos,xerr=[[p-lo],[hi-p]],fmt=mark,ms=4.25 if not j else 3.7,
                           mfc=col if not j else 'white',mec=col,mew=1,elinewidth=1.22,
                           capsize=2.5,color=col,zorder=3)
                put_left = (p<0 and lo>-.734*extent) or (p>=0 and hi>=.734*extent)
                if put_left:
                    loc,align=lo-extent*.055,'right'
                else:
                    loc,align=hi+extent*.055,'left'
                label=f'{p:+.1f}'.replace('-','−')
                a.text(loc,ypos,label,ha=align,va='center',color=col,fontsize=8.05,
                       bbox=dict(facecolor='white',edgecolor='none',pad=.04),zorder=4)
        a.set_title('Qwen2.5-VL-'+m+'B',loc='center',pad=6.8,fontsize=10.5,fontweight='bold')
    legend=[Line2D([],[],marker=v,color=c,linewidth=1.1,mfc='white' if j else c,ms=4.6,
                   label=str(k)+' retained sites') for j,(c,v,k) in enumerate(zip(COLORS,MARKS,(96,384),strict=True))]
    if n==1:
        fig.legend(handles=legend,ncol=2,bbox_to_anchor=(.53,.043),loc='center',
                   handletextpad=.55,columnspacing=1.3,fontsize=8.25)
    else:
        fig.text(.035,.054,'Accuracy gap M − C (percentage points)',ha='left',va='center',fontsize=9)
        fig.legend(handles=legend,ncol=2,bbox_to_anchor=(.731,.056),loc='center',
                   handletextpad=.55,columnspacing=1.5,fontsize=8.6)
    return fig


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--models',type=int,nargs='+',default=[3,7],choices=(3,7))
    opts=p.parse_args()
    assert len(set(opts.models))==len(opts.models)
    opts.directory.mkdir(parents=True,exist_ok=True)
    records,stamp=extract(opts.models)
    name='ratios' if len(opts.models)==2 else 'ratios_'+str(opts.models[0])
    save(draw(records),opts.directory/name,records,stamp)

