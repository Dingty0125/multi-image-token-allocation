"""Three comparisons at the same 25% final retention, with paired simultaneous intervals."""
import math
from .style import args,save,plt,lines,interval,stamp,M,C,INK,MUTED,GRID
from analysis.matched_effects import DOMAINS
from analysis.rates import SIZES
from rerun.programs.fraction_design import widths

LABEL={'photo':'Photos','cord':'Receipts','mp':'Pages'}


def dots(ax,rows,key,title,low,high,ticks,out,first):
    lines(ax,'v',ticks)
    ax.set(xlim=(low,high),ylim=(-.55,6.58),yticks=[])
    ax.set_xlabel(title,labelpad=2.2)
    for i,row in enumerate(rows):
        y=row['y']
        a,v,b=interval(row[key])
        assert low<a<=v<=b<high
        label=row['scope']+'.'+key
        out[label]=[a,v,b]
        if key=='D':
            c=M if a>0 else C if b<0 else MUTED
        else:
            c=INK
        ax.plot([a,b],[y,y],lw=1.2,color=c)
        ax.plot(v,y,lw=0,marker='o' if row['reader']=='3' else 's',
                ms=4.5,markeredgecolor=c,markeredgewidth=1,
                markerfacecolor=c if row['reader']=='3' else 'white')
        ax.text(1.04,y,stamp(v),ha='left',va='center',color=c,transform=ax.get_yaxis_transform())
        if first:
            ax.text(-.06,y,row['reader']+'B',ha='right',va='center',transform=ax.get_yaxis_transform())
            if i%2==0:
                ax.text(-.29,y-.46,LABEL[row['domain']],weight='bold',ha='right',
                        va='center',transform=ax.get_yaxis_transform())


def select(data):
    rows=[]
    for di,(domain,mark) in enumerate(DOMAINS.items()):
        n=768 if domain=='mp' else 384
        k=widths(n)[1]
        source='pages' if mark=='d' else 'p'+mark+'eval3'
        assert data['preview'][source]['requests']==SIZES[di][1]
        for mi,m in enumerate('37'):
            scope=domain+'.'+m+'.n2.'
            priced='k'+mark+'eval'+m+'.'+str(k)+'.'
            joint=data['original']['matched']['scores']
            menu=data['original']['priced']['scores']
            assert math.isclose(joint[scope+'O-B']['est'],menu[priced+'gain']['est'])
            rows.append(dict(G=joint[scope+'O-B'],D=joint[scope+'M-C'],
                             paid=menu[priced+'O'],scope=scope[:-1],reader=m,domain=domain,
                             y=6.1-2.58*di-.94*mi))
    return rows


def main():
    data,directory,digest=args(__doc__)
    fig=plt.figure(figsize=(6.95,1.75))
    records={}
    rows=select(data)
    # Both panels of the O minus B comparison use identical axes. D has a symmetric range.
    for i,arguments in enumerate([
        ('G','O minus B (points)',-20,56,[-20,0,20,40]),
        ('D','M minus C (points)',-38,38,[-30,-15,0,15,30]),
        ('paid','O minus wider B (points)',-20,56,[-20,0,20,40]),
    ]):
        ax=fig.add_axes([.143+.292*i,.232,.21,.742])
        dots(ax,rows,*arguments,records,i==0)
    save(fig,directory/'contrasts',records,digest)


if __name__=='__main__':
    main()
