"""Exact extra-query cost for the four contrasts of a fixed scalar attention head."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from .style import INK,GRID,M,C,MUTED,plt,save
from matplotlib.patches import FancyArrowPatch,Rectangle,Circle
from controls.probe_price import exact_trial


def extract():
    run=exact_trial(12)
    assert run['period']==96 and run['initial']==965
    entries={}
    for i,tag in [(0,'four'),(2,'five'),(5,'weighted')]:
        s=run['designs'][i]
        edges=[[x%96,(-y)%96,x+y,a] for x,y,a,b in s['probes'] if b==1]
        assert sum(t[2] for t in edges)==s['positions']
        assert len(edges)==s['limit']
        entries[tag]=dict(queries=s['probes'],edges=edges,positions=s['positions'])
    return entries


def draw(entries):
    fig=plt.figure(figsize=(7.02,2.47),dpi=200)
    ax=fig.add_axes([0,0,1,1])
    ax.set_xlim(0,504)
    ax.set_ylim(0,177)
    ax.axis('off')
    centers=[81,251,422]
    targets=[48,60,72,84]
    def node(x,y,j):
        if j==0:
            ax.add_patch(Rectangle((x-8,y-8),16,16,facecolor=INK,edgecolor=INK,zorder=3))
        else:
            special=j in targets
            ax.add_patch(Circle((x,y),9.1,facecolor=M if special else 'white',
                                edgecolor=M if special else MUTED,lw=.95,zorder=3))
        ax.text(x,y,str(j),fontsize=9,color='white' if j in targets or j==0 else INK,va='center',ha='center',zorder=4)
    def edge(n,m,cost,weighted,shift=(0,0),rad=0):
        color=C if weighted else MUTED
        path=FancyArrowPatch(n,m,arrowstyle='-',color=color,lw=1.35 if weighted else .94,
                             linestyle=(0,(3,1.5)) if weighted else '-',connectionstyle=f'arc3,rad={rad}')
        ax.add_patch(path)
        u=(n[0]+m[0])/2+shift[0]
        v=(n[1]+m[1])/2+shift[1]
        ax.text(u,v,str(cost),color=color,fontsize=8.4,ha='center',va='center',
                bbox=dict(facecolor='white',edgecolor='none',pad=.5))
    for center,kind,title in zip(centers,entries,('Four ordinary','Five ordinary','Five ordinary + one weighted'),strict=True):
        obj=entries[kind]
        ax.text(center,168,title,ha='center',va='center',fontsize=9.6,fontweight='bold')
        ax.text(center,28,str(obj['positions'])+' positions',ha='center',va='center',
                color=INK,fontsize=10.7,fontweight='bold')
        if kind=='four':
            xy={0:(center+43,147),84:(center+43,98),48:(center-43,98),
                60:(center+43,49),72:(center-43,49)}
        else:
            xy={v:(center-60+40*i,49) for i,v in enumerate(targets)}
            if kind=='five':
                xy.update({0:(center,147),1:(center,113)})
            else:
                xy.update({95:(center+37,139),1:(center-19,123)})
        for s,t,c,a in obj['edges']:
            delta=(0,0)
            rad=0
            if kind=='weighted' and {s,t}=={1,95}:
                rad=.47 if a==2 else -.47
                delta=(4,-13.5) if a==2 else (-4,13.5)
            elif kind=='five' and 0 in (s,t):
                delta=(9,0)
            elif kind=='four' and 0 in (s,t):
                delta=(12,0)
            elif kind=='weighted':
                delta=((xy[t][0]-xy[s][0])*.12,(xy[t][1]-xy[s][1])*.12)
            edge(xy[s],xy[t],c,a==2,delta,rad)
        for v,(x,y) in xy.items():
            node(x,y,v)
    for x in (165,337):
        ax.plot([x,x],[23,156],color=GRID,lw=.55)
    ax.scatter([47,147],[8,8],s=36,c=[M,'white'],edgecolors=[M,MUTED],lw=.9)
    ax.scatter([240],[8],s=37,c=INK,marker='s',lw=0)
    for x,name in [(55,'Required offset'),(155,'Other offset'),(249,'Known zero'),(355,'Weighted reading')]:
        ax.text(x,8,name,fontsize=8.6,va='center',ha='left')
    ax.plot([334,349],[8,8],color=C,lw=1.4,ls=(0,(3,1.5)))
    return fig


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    opts=p.parse_args()
    opts.directory.mkdir(exist_ok=True,parents=True)
    entries=extract()
    src=Path(__file__).resolve().parents[1]/'controls'/'probe_price.py'
    save(draw(entries),opts.directory/'probe_price',entries,sha256(src.read_bytes()).hexdigest())

