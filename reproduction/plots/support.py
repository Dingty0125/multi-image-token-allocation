"""Spatial inclusion across the 372 receipts and ranking-by-width interaction, Qwen2.5-VL 3B."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import gzip,json
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from .style import save,plt,INK,GRID,MUTED,C,M,interval
from analysis import geometric as geo


def read(root):
    paths=[root/'support.json.gz',root/'receipts'/'rktrain3.json.gz',
           root/'geometric'/'zxtrain3.json.gz',root/'geometric'/'zxtrains.json.gz']
    digest=sha256()
    for p in paths:digest.update(sha256(p.read_bytes()).digest())
    counts=json.loads(gzip.decompress(paths[0].read_bytes()))
    assert counts['grid']==[24,16] and counts['documents']==372
    spatial=counts['geometry']
    assert sorted(spatial)==list(range(384)) and spatial[0]==183
    stats=geo.compare('train',root,False)['score']
    assert len(stats['simultaneous'])==25
    levels=['f1','n4','n4-f1']
    cells={label:[interval(stats['scores'][key+'.'+v]) for v in levels] for key,label in
           [('saliency3','Saliency'),('spatial3','Coverage'),('priority','Contrast')]}
    for t in range(3):
        assert abs(cells['Coverage'][t][1]-cells['Saliency'][t][1]-cells['Contrast'][t][1])<1.e-8
    grids={}
    for k in (48,192):
        src=counts['summary']['rktrain3'][str(k)]
        a=src['hits']
        assert len(a)==384 and sum(a)==372*k and min(a)>=0 and max(a)<=372
        assert sum(a[i] for i in spatial[:k])==src['common']
        b=[372*int(i in spatial[:k]) for i in range(384)]
        grids[str(k)]=dict(Saliency=a,Coverage=b,average_common=src['common']/372)
    return dict(groups=186,images=372,grids=grids,cells=cells,draws=stats['draws']),digest.hexdigest()


def number(x):
    return f'{x:+.1f}'.replace('-','−')


def draw(t):
    fig=plt.figure(figsize=(7.03,2.28),dpi=180)
    cm=LinearSegmentedColormap.from_list('selection',['#F1F5F5','#91C6CE','#378195','#123E56'])
    def caption(x,y,s,**kw):
        fig.text(x,y,s,ha=kw.pop('align','center'),va='center',**kw)
    caption(.018,.934,'(a)  Selection frequency',weight='bold',fontsize=10.1,align='left')
    caption(.445,.934,'(b)  Coefficient change vs. count change',weight='bold',fontsize=10.1,align='left')
    for j,label in enumerate(('Saliency','Coverage')):
        x=.046+.183*j
        caption(x+.070,.825,label,weight='bold',fontsize=9.45)
        for i,k in enumerate(('48','192')):
            w=.065
            y=.267
            left=x+i*.076
            a=fig.add_axes([left,y,w,w*(7.03/2.28)*1.5])
            vals=np.asarray(t['grids'][k][label]).reshape(24,16)
            a.imshow(vals,extent=(0,16,24,0),origin='upper',interpolation='nearest',cmap=cm,vmin=0,vmax=t['images'])
            a.set_xlim(0,16);a.set_ylim(24,0);a.set_xticks([]);a.set_yticks([])
            for edge in a.spines.values():edge.set_visible(True);edge.set_linewidth(.45)
            caption(left+w/2,y-.056,k,fontsize=8.1)
        caption(x+.070,.103,'sites per image',color=MUTED,fontsize=8.25)
    bar=fig.add_axes([.071,.64,.276,.033])
    bar.imshow(np.linspace(0,1,128).reshape(1,-1),cmap=cm,aspect='auto')
    bar.set_axis_off()
    caption(.054,.657,'0',fontsize=7.8)
    caption(.381,.657,'100%',fontsize=7.8)
    a=fig.add_axes([.515,.26,.41,.55])
    a.set_xlim(-.36,1.36);a.set_ylim(-32,40)
    a.set_xticks([0,1],['96','384'])
    a.set_yticks([-20,0,20,40],['−20','0','20','40'])
    a.spines['left'].set_visible(False)
    a.grid(True,axis='y',color=GRID,ls=(0,(3,2)),lw=.5,zorder=0)
    a.axhline(0,color=MUTED,lw=.78,zorder=1)
    a.set_ylabel('M − C (points)',labelpad=3.8)
    a.set_xlabel('Total retained sites',labelpad=2.8)
    for j,(name,col,mark) in enumerate((('Saliency',M,'o'),('Coverage',C,'D'))):
        obs=t['cells'][name]
        mean=[v[1] for v in obs[:2]]
        xs=[0,1]
        a.plot(xs,mean,color=col,lw=1.35,ls='-' if not j else (0,(3,2)),zorder=2)
        for i,(lo,p,hi) in enumerate(obs[:2]):
            a.errorbar(i,p,yerr=[[p-lo],[hi-p]],ms=4.4 if j else 5,marker=mark,
                       mfc=col if not j else 'white',mec=col,mew=1.05,elinewidth=1.05,capsize=3,color=col,zorder=4)
            a.text(i+(-.068 if not i else .068),p,number(p),ha='left' if i else 'right',fontsize=8.4,
                   va='center',weight='bold',color=col,bbox=dict(facecolor='white',edgecolor='none',pad=.1))
        a.text(.57,-11.4 if j else 20.2,name,ha='center',va='center',weight='bold',color=col,
               fontsize=8.7,bbox=dict(facecolor='white',edgecolor='none',pad=.15))
    return fig


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--data',type=Path,default=geo.DATA.parent)
    a=p.parse_args()
    v,digest=read(a.data)
    a.directory.mkdir(parents=True,exist_ok=True)
    save(draw(v),a.directory/'support',v,digest)
