"""Receipt gains with total multiplier sum fixed and images encoded jointly."""
from paper_plot_style import WIDTH,BLUE,INK,RUST,FADE,RULE,canvas,label,line,export
from series import load,same

CURRENT=load('rank-recovery')['score']
OLD=load('priority-recovery')['score']['primary']
BOUND=load('gain-turnover')
assert CURRENT['denominator']==1488


def values(m,k):
    r=CURRENT['points'][m][k]
    a,b=[r['levels'][s] for s in ('f1','n4')]
    v=r['changes']['fixed']
    u=BOUND[m+'.'+k+'.fixed.score']
    target=m+'.'+k+'.fixed'
    if k=='RR':
        x=CURRENT['terms'][target]
    else:
        assert r==OLD['points'][m][k]
        x=OLD['terms'][target]
    assert (a['g'],b['g'],v['common'])==(u['low']['g'],u['high']['g'],u['common'])
    assert (v['shared'],v['others'])==(u['shared'],u['membership'])
    assert v['shared']+v['others']==v['net']==b['h']-a['h']==u['net']
    same(x['estimate'],u['net']/1488)
    return [a['g'],b['g'],v['common'],v['shared'],v['others']],[
        100*x[t] for t in ('estimate','low','high')]


def fmt(x,d=0):
    return f'{x:+.{d}f}'.replace('-','−')


def make():
    f,ax=canvas(171)
    cols=[95,130,165,208,249]
    start,stop=282,WIDTH-40
    def pos(v):return start+(v+40)/80*(stop-start)
    line(ax,0,WIDTH,1,INK,.82)
    for a,b,name in ((77,184,'Requests gained'),(189,269,'Signed units')):
        label(ax,(a+b)/2,12,name,10,bold=True)
        line(ax,a,b,21)
    label(ax,(start+WIDTH)/2,12,'Change in H (points)',10,bold=True)
    line(ax,start-8,WIDTH,21)
    for x,name in zip([20,56,*cols],['Reader','Rank','96','384','Shared','Same','In/out'],strict=True):
        label(ax,x,31,name,9.5,bold=True)
    for n in (-40,-20,0,20,40):
        label(ax,pos(n),31,str(n).replace('-','−'),9.25,color=FADE)
        ax.plot([pos(n)]*2,[41,165],color=RULE,lw=.7 if not n else .3,
                alpha=1 if not n else .50,zorder=0)
    line(ax,0,WIDTH,41)
    line(ax,0,WIDTH,103)
    for j,m in enumerate(('3','7')):
        base=52+62*j
        label(ax,19,base+20,m+'B',10.3,bold=True)
        for i,k in enumerate(('SS','GG','RR')):
            y=base+20*i
            z,(v,lo,hi)=values(m,k)
            assert -40<lo<v<hi<40
            label(ax,56,y,k,10,bold=k!='GG')
            for c,(x,a) in enumerate(zip(cols,z,strict=True)):
                color=INK if c<3 else (BLUE if a>0 else RUST)
                label(ax,x,y,str(a) if c<3 else fmt(a),10,color=color)
            color=BLUE if lo>0 else (RUST if hi<0 else FADE)
            ax.plot([pos(lo),pos(hi)],[y,y],lw=1.2,color=color)
            for w in (lo,hi):
                ax.plot([pos(w),pos(w)],[y-2.6,y+2.6],lw=.76,color=color)
            ax.plot(pos(v),y,'o' if lo*hi<=0 else 'D',ms=4.8,mec=color,mew=.95,
                    mfc='white' if lo*hi<=0 else color)
            label(ax,WIDTH-1,y,fmt(v,2),9.8,ha='right',bold=True,color=color)
    line(ax,0,WIDTH,166,INK,.82)
    export(f,'membership')


if __name__=='__main__':make()