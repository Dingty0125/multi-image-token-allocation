"""Independent questions and synchronized development costs on the 3B reader."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256

from analysis.checked_preview import SEAL,report
from analysis.execution import DATA
from .style import plt,INK,GRID,MUTED,save
from matplotlib.patches import Patch


SHORT='#2E638E'
LONG='#93521E'
READ='#D6E1E9'
SELECT='#45637B'
ARMS=('S384','S576','L576','S768','L768')
Y=(4.42,3.13,2.13,.84,-.16)


def extract(root):
    result=report(root)
    clock=result['timing']
    answers=result['single']['primary']
    assert clock['groups']==32 and clock['calls']==1152
    assert answers['groups']==173 and answers['requests']==834
    data={}
    for key in ARMS:
        control='B'+key[1:]
        pair=key+'-'+control
        grade=answers['joint']['scores']['live.'+pair]
        time=clock['joint']['scores']['four_ms.'+pair]
        def band(x,factor=1):
            z=[factor*x[t] for t in ('sim_lo','est','sim_hi')]
            assert z[0]<z[1]<z[2]
            return z
        spend=clock['mean'][key]
        ref=clock['mean'][control]
        assert spend['reader']+spend['preview']==ref['reader']==int(key[1:])
        assert abs(time['est']-spend['four_ms']+ref['four_ms'])<1.e-10
        assert abs(grade['est']-answers['arms'][key]['live']['avg']+answers['arms'][control]['live']['avg'])<1.e-10
        data[key]=dict(positions=[int(spend['preview']),int(spend['reader'])],score=band(grade,100),
                       time=band(time),kv=spend['kv_mib']-ref['kv_mib'])
    return data


def draw(data):
    fig=plt.figure(figsize=(7.03,2.32),dpi=175)
    ax,ans,ms=[fig.add_axes([x,.192,w,.63]) for x,w in [(.104,.225),(.418,.239),(.752,.224)]]
    for panel,caption in zip((ax,ans,ms),('Visual positions','ANLS change (points)','Time change (ms)'),strict=True):
        panel.set_ylim(-.79,5.02)
        panel.set_yticks([])
        for spine in panel.spines.values():
            spine.set_visible(False)
        for y in (3.775,1.485):
            panel.axhline(y,color=GRID,lw=.52)
        panel.set_title(caption,pad=5.5,fontsize=10,fontweight='bold')
        panel.tick_params(axis='x',labelsize=8.5,pad=1.4)
    ax.set_xlim(0,768)
    ax.set_xticks([])
    for key,y in zip(ARMS,Y,strict=True):
        preview,reader=data[key]['positions']
        ax.text(-35,y,'Short' if key[0]=='S' else 'Long',fontsize=8.5,va='center',ha='right',color=SHORT if key[0]=='S' else LONG)
        for left,width,color,letter in [(0,preview,SELECT,'white'),(preview,reader,READ,INK)]:
            ax.barh(y,width,left=left,height=.69,color=color,edgecolor='white',lw=.5)
            ax.text(left+width*.5,y,str(width),color=letter,ha='center',va='center',fontsize=8.1)
        ax.text(preview+reader+18,y,str(preview+reader),va='center',ha='left',fontsize=8.6)
    ax.legend(handles=[Patch(color=SELECT,label='Preview'),Patch(color=READ,label='Read')],
              loc='upper center',bbox_to_anchor=(.43,-.013),ncol=2,handlelength=1,
              fontsize=8.5,columnspacing=.95,handletextpad=.5,borderaxespad=0)
    for panel,metric,limits,ticks in [(ans,'score',(-25,8),(-20,-10,0)),(ms,'time',(-2,50),(0,10,20,30,40,50))]:
        panel.set_xlim(*limits)
        panel.set_xticks(ticks)
        for x in ticks:
            panel.axvline(x,color=MUTED if x==0 else GRID,lw=.75 if x==0 else .42,ls='-' if x==0 else ':')
        for key,y in zip(ARMS,Y,strict=True):
            lo,p,hi=data[key][metric]
            color,marker=(SHORT,'o') if key[0]=='S' else (LONG,'D')
            panel.errorbar(p,y,xerr=[[p-lo],[hi-p]],fmt=marker,color=color,linewidth=1.25,
                           capsize=2.25,elinewidth=1.15,markersize=4.4,markeredgewidth=.85)
            if metric=='score':
                label=f'{p:+.1f}'.replace('-','−') if abs(p)>.05 else f'{p:+.2f}'
                panel.text(hi+1.3 if lo<-15 else lo-1.3,y,label,fontsize=8.1,va='center',
                           color=INK,ha='left' if lo<-15 else 'right',bbox=dict(facecolor='white',edgecolor='none',pad=.1))
            else:
                panel.text(lo-1.9,y,f'+{p:.1f}',fontsize=8.1,va='center',ha='right',
                           bbox=dict(facecolor='white',edgecolor='none',pad=.1))
    fig.text(.537,.039,'Higher is better',color=MUTED,ha='center',fontsize=8.4)
    fig.text(.864,.039,'Lower is faster',color=MUTED,ha='center',fontsize=8.4)
    return fig


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--data',type=Path,default=DATA.parent)
    opts=p.parse_args()
    opts.directory.mkdir(exist_ok=True,parents=True)
    records=extract(opts.data)
    save(draw(records),opts.directory/'preview_cost',records,sha256((opts.data/SEAL).read_bytes()).hexdigest())

