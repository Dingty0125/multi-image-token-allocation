"""Empirical stopping depths for checking two signs in one evaluation panel."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from matplotlib.lines import Line2D
from analysis import sampled_audit as a
from .style import plt,M,C,INK,GRID,MUTED,save

NAMES={'rktrain3':'Qwen 3B · saliency','rktrain7':'Qwen 7B · saliency',
       'zxtrain3':'Qwen 3B · spatial','zxtrains':'SmolVLM2 · spatial'}


def extract(keys):
    x,files=a.corpus(keys=keys)
    stop,sign,safe,digest=a.simulate(x)
    truth=np.sign(x.sum(0))
    hist={}
    for j,key in enumerate(keys):
        p=slice(2*j,2*j+2)
        row={}
        for label,v in [('audit',stop),('safe',safe)]:
            d=v[:,p].max(1)
            row[label]=np.bincount(d,minlength=a.SIZE+1).tolist()
            assert row[label][0]==0 and sum(row[label])==a.REPLAYS
        row['errors']=int(((sign[:,p]!=truth[p]).any(1)).sum())
        hist[key]=row
    proof={'groups':a.SIZE,'replays':a.REPLAYS,'seed':a.SEED,'orders':digest,'files':files,
           'histogram':hist,'threshold':a.THRESHOLD}
    return proof,sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def draw(obj):
    n=obj['groups']
    nr=len(obj['histogram'])//2
    assert nr in (1,2) and len(obj['histogram'])==2*nr
    height=2.14+(nr-1)*1.64
    fig=plt.figure(figsize=(7.03,height),dpi=180)
    for i,(key,d) in enumerate(obj['histogram'].items()):
        row,col=divmod(i,2)
        offset=(nr-1-row)*1.64
        ax=fig.add_axes([.096+col*.482,(.40+offset)/height,.389,1.055/height])
        ax.set_xlim(0,n)
        ax.set_ylim(0,1.035)
        ax.set_yticks([0,.5,1],['0','50%','100%'])
        ax.set_xticks([0,50,100,150,n])
        ax.tick_params(labelsize=8,pad=3)
        ax.grid(axis='y',color=GRID,linewidth=.55,linestyle='--',zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(NAMES[key],fontsize=10,pad=4,fontweight='bold',loc='left')
        for label,color,ls in [('audit',M,'-'),('safe',C,(0,(4,1.5)))]:
            x=np.arange(n+1)
            y=np.cumsum(d[label])/obj['replays']
            med=int(np.searchsorted(y,.5))
            ax.step(x,y,where='post',color=color,lw=1.65,ls=ls)
            ax.vlines(med,0,.5,color=color,lw=.65,alpha=.8,ls=(0,(2,2)))
            ax.plot([med],[.5],'o',color=color,mec='white',mew=.5,ms=4.4)
            # Put the median next to the curve, away from the staircase.
            side=-1 if med>n-20 or (label=='audit' and med>n-40) else 1
            h=.64 if side<0 and label=='audit' else .38
            if side<0 and label=='safe':h=.26
            ax.text(med+side*5,h,str(med),color=color,fontsize=8.3,fontweight='bold',
                    va='center',ha='left' if side>0 else 'right')
    fig.text(.011,.5,'Audits decided',rotation=90,va='center',fontsize=8.6,color=INK)
    fig.text(.515,.044/height,'Receipt pairs examined',ha='center',fontsize=9,color=INK)
    handles=[Line2D([0],[0],color=M,lw=1.8,label='Sequential audit (5% family risk)'),
             Line2D([0],[0],color=C,lw=1.8,ls=(0,(4,1.5)),label='Exact sign for every completion')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.503,1.016),fontsize=8.8,ncol=2,columnspacing=2,
               handlelength=2.2)
    return fig


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--saliency',action='store_true')
    args=p.parse_args()
    data,digest=extract(a.SETS[:2] if args.saliency else a.SETS)
    args.directory.mkdir(exist_ok=True,parents=True)
    save(draw(data),args.directory/('sampled_saliency' if args.saliency else 'sampled'),data,digest)


if __name__=='__main__':main()

