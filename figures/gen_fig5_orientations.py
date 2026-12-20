"""Same visible coordinates, different source diversity across the two images."""
from collections import Counter
import sys
from matplotlib.patches import Rectangle
from series import HERE, load, write
from paper_plot_style import canvas, line, label, export, INK, BLUE, RUST, RULE, FADE, WIDTH
sys.path.insert(0,str(HERE.parent/'reproduction'))
from analysis import copy_orientation as event


def demo():
    # The two highest-ranked positions in this eight-site sketch have raster indices 1 and 5.
    all_sites = list(range(1,9))
    donors = [1,5]
    extras = [i for i in all_sites if i not in donors]
    supply = [donors[((2*j+1)*len(donors))//(2*len(extras))] for j in range(len(extras))]
    mapping = dict(zip(extras,supply,strict=True))
    copies = [mapping.get(i,i) for i in all_sites]
    assert Counter(copies)=={1:4,5:4}
    return {'B':[all_sites,all_sites], 'S':[all_sites,copies], 'R':[copies,all_sites]}


def derive():
    z = event.analyze()
    assert z == load('copy-orientation')
    rows = [dict(reader=r['model'], k=r['width'], R=r['total']['opposite'],
                 S=r['total']['selected'], B=r['total']['baseline'])
            for r in z['rows'] if r['grade']=='score' and r['scope']=='full']
    assert [(r['reader'],r['k']) for r in rows]==[('3',96),('3',384),('7',96),('7',384)]
    return dict(example=demo(), amounts=rows)


def draw(src):
    fig, ax = canvas(136)
    label(ax,2,8,'Which positions share a source?',10.6,ha='left',bold=True)
    label(ax,238,8,'Correct totals on 1,488 requests',10.6,ha='left',bold=True)
    line(ax,2,222,18,INK,.85)
    line(ax,238,WIDTH-2,18,INK,.85)
    for x,t in [(70,'Predicted receipt'),(173,'Other receipt')]:
        label(ax,x,30,t,9.3,bold=True)
    for y,(key,grids) in zip((51,76,101),src['example'].items(),strict=True):
        label(ax,9,y,key,10,bold=True,color={'B':INK,'S':BLUE,'R':RUST}[key])
        for middle,nums in zip((70,173),grids,strict=True):
            repeated=len(set(nums))<8
            for i,c in enumerate(nums):
                x=middle+(i-3.5)*11.6
                shades=('#D9EAF2','#F0F7FA') if key=='S' else ('#F8DECD','#FCF2EB')
                fill=shades[int(c!=1)] if repeated else '#F1F3F4'
                edge=(BLUE if key=='S' else RUST) if repeated else RULE
                ax.add_patch(Rectangle((x-5.75,y-7.8),11.5,15.6,fc=fill,ec=edge,lw=.45))
                label(ax,x,y+.5,c,9.2,color=edge if repeated else INK,bold=repeated)
    label(ax,112,124,'Each number identifies a source within one receipt.',9,color=FADE)
    for x,t in [(249,'Size'),(275,'K'),(423,'R'),(453,'B'),(482,'S')]:
        label(ax,x,30,t,9.5,bold=True,color={'R':RUST,'S':BLUE}.get(t,INK))
    start,span=293,111
    coord=lambda val:start+val/1000*span
    for v in [0,500,1000]:
        x=coord(v)
        ax.plot([x,x],[40,112],color='#DAE0E3',lw=.6,zorder=1)
        label(ax,x,30,str(v),8.7,color=FADE)
    for y,row in zip((49,67,87,105),src['amounts'],strict=True):
        label(ax,249,y,row['reader']+'B',9.4)
        label(ax,275,y,row['k'],9.4)
        assert 0<=row['R']<row['B']<row['S']<=1000
        line(ax,coord(row['R']),coord(row['S']),y,FADE,1.15)
        for x,key,color,shape in [(423,'R',RUST,'s'),(453,'B',INK,'|'),(482,'S',BLUE,'o')]:
            v=row[key]
            label(ax,x,y,v,9.45,bold=key!='B',color=color)
            ax.plot([coord(v)],[y],marker=shape,markersize=8 if key=='B' else 5,
                    markerfacecolor=color,markeredgewidth=1.5 if key=='B' else .5,
                    markeredgecolor=color,ls='none',zorder=3)
    for x,key,color,shape in [(249,'Reversed',RUST,'s'),(333,'Balanced',INK,'|'),(417,'Selected',BLUE,'o')]:
        ax.plot([x],[124],marker=shape,markersize=8 if key=='Balanced' else 5,
                markerfacecolor=color,markeredgewidth=1.5 if key=='Balanced' else .5,
                markeredgecolor=color,ls='none')
        label(ax,x+8,124,key,9,ha='left',color=color)
    export(fig,'orientations')


if __name__=='__main__':
    src=derive()
    write('orientations',src)
    draw(src)
