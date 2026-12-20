"""Feature provenance for the four document prefixes, computed from the recorded design."""
from collections import Counter
import sys
from matplotlib.patches import Rectangle
from series import HERE, write
from paper_plot_style import canvas, line, label, export, INK, BLUE, RUST, RULE, FADE, WIDTH
sys.path.insert(0,str(HERE.parent/'reproduction'))
from rerun.fetch import fetch_design as design


def run(ranks, winner):
    sites, vectors = design.layouts(ranks,winner)
    bank = set(sites[0])
    assert sites[1] == sites[2] and sum(len(v) for v in sites)==4*384
    records = {}
    for i,name in enumerate(design.ROWS):
        source=Counter()
        for position, donor in zip(sites[i],vectors[i],strict=True):
            page = position//design.SIZE
            assert page == donor//design.SIZE
            if position != donor:
                assert page == winner and position not in bank and donor in bank
                kind = 'copied'
            elif donor not in bank:
                assert page == winner
                kind = 'new'
            else:
                kind = 'stored' if page == winner else 'other'
            source[kind]+=1
        assert sum(source.values()) == 384 and all(v%24==0 for v in source.values())
        unique=len(set(vectors[i]))
        extra=len(set(vectors[i])-bank)
        assert extra==source['new'] and unique+source['copied']==384
        weights=[]
        for j,step in enumerate(design.branch(winner)):
            if step[0]!=i:
                continue
            q,r=divmod(step[1+winner],24)
            assert r==0 and design.ACTIONS[j]==(name,q)
            weights.append(q)
        records[name]=dict(sources=dict(source),unique=unique,extra=extra*2048*2//1024,weights=weights)
    return records


def source():
    a=list(range(design.SIZE))
    b=[(37*x+5)%design.SIZE for x in a]
    records=run([a,b],0)
    for ranks in ([a,b],[list(reversed(b)),a]):
        for winner in (0,1):
            assert run(ranks,winner)==records
    assert sum(len(z['weights']) for z in records.values())==21
    return dict(rows=records,grid=list(design.LEVELS))


STYLES = {
    'stored': ('Winner, stored',BLUE,BLUE,'white',None),
    'new': ('Winner, fetched',RUST,RUST,'white',None),
    'copied': ('Winner, copied','#FFF8EF',RUST,INK,'////'),
    'other': ('Runner-up, stored','#DCE7EC',FADE,INK,None)
}


def picture(data):
    fig,ax=canvas(138)
    line(ax,0,WIDTH,.7,INK,.9)
    line(ax,0,WIDTH,137,INK,.9)
    x0,x1=48,314
    label(ax,1,11,'Prefix',10,'left',True)
    label(ax,(x0+x1)/2,11,'Source of the 384 visual vectors',10,'center',True)
    for x,title in [(354,'Distinct'),(419,'Fetch'),(475,'$j$')]:
        label(ax,x,11,title,10,'center',True)
    line(ax,0,WIDTH,20,RULE,.55)
    for i,(key,r) in enumerate(data['rows'].items()):
        y=34+21*i
        label(ax,1,y,'$'+key+'$' if key!='Hard' else key,10.7,'left')
        left=x0
        for part,(_,color,edge,fg,hatch) in STYLES.items():
            count=r['sources'].get(part,0)
            if count==0:
                continue
            size=(x1-x0)*count/384
            ax.add_patch(Rectangle((left+.65,y-8),size-1.3,16,facecolor=color,
                                   edgecolor=edge,linewidth=.54,hatch=hatch))
            if part=='new':
                # A different texture also distinguishes fetched features in grayscale.
                for offset in range(6,int(size)-2,6):
                    if abs(offset-size/2) < 13:
                        continue
                    ax.plot([left+offset]*3,[y-5,y,y+5],marker='o',markersize=1.35,
                            color='white',markeredgewidth=0,linestyle='none')
            if hatch:
                ax.add_patch(Rectangle((left+size/2-12,y-7),24,14,facecolor=color,edgecolor='none'))
            label(ax,left+size/2,y+.3,count,10.1,'center',True,fg)
            left+=size
        assert abs(left-x1)<1e-7
        label(ax,354,y,r['unique'],10.4)
        label(ax,419,y,str(r['extra'])+' KiB',10.4)
        grid=r['weights']
        label(ax,475,y,'$J$' if grid==data['grid'] else ', '.join(map(str,grid)),10.4)
    line(ax,0,WIDTH,111,RULE,.55)
    for x,(part,(word,fc,ec,_,hatch)) in zip((10,125,245,362),STYLES.items(),strict=True):
        ax.add_patch(Rectangle((x,119),15,9,facecolor=fc,edgecolor=ec,linewidth=.55,hatch=hatch))
        if part=='new':
            for dx in (3,7.5,12):
                ax.plot([x+dx]*2,[121.35,125.65],marker='o',markersize=1.35,
                        color='white',markeredgewidth=0,linestyle='none')
        label(ax,x+21,124,word,9.7,'left')
    export(fig,'fetch-layout')


if __name__=='__main__':
    data=source()
    write('fetch-layout',data)
    picture(data)
