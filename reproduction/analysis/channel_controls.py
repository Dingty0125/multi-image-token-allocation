"""Ordinary single-call levels, prompt accounting and split versus native drift on common actions."""
import numpy as np
from . import channel_policy as p,arrival_stats as base,channel_inputs as src

PAID=('C','short','H','M','base','b576','wide','widen','dense')
SPLIT={'C':'H.00','short':'H.ShortO','H':'H.11','M':'G.11','base':'H.B'}


def controls(reader,old,small,large,words,levels):
    ordinary={}
    prices={}
    prob=base.p.probabilities('window',small,large,(),None)
    for key in ('ratio','one'):
        arms=base.p.arms('window',4,key)
        y=np.asarray([[base.boxes(q['calls'][a])[:,0] for a in arms] for q in old])
        length=np.asarray([[q['calls'][a][0][2] for a in arms] for q in old])
        text=[q['reader_text'] for q in old]
        cost=base.p.prices('window',reader,prob,words,(),None,text,length)
        for name in PAID:
            label=key+'.'+name
            grade=np.einsum('ij,ijm->m',prob[name],y)/4
            ordinary[label]=grade
            prices[label]={k:v/2 for k,v in cost[name].items()}
            assert prices[label]['requests']==2
            if key=='ratio' and name in SPLIT:ordinary['drift.'+name]=levels[SPLIT[name]]-grade
            if key=='one' and name in ('base','b576','wide','widen','dense'):p.near(ordinary['ratio.'+name],grade)
    return ordinary,prices


def deployment(key):
    """Charge a literal clean two-question program. Alternative caching assumes compatible physical prefixes."""
    # B has no selector. 00,10,01 read both original long decisions. Short uses both short decisions.
    if key=='B':cost,n,repeat=0,0,True
    elif key.startswith('Short'):cost,n,repeat=192,2,key=='ShortM'
    elif key in ('00','10','01'):cost,n,repeat=384,2,key=='10'
    else:cost,n,repeat=384,1,True
    return cost,n,repeat


def cost(g,row,long,small):
    words=[v['selector_text'] for v in g['questions']]
    text=[q['reader_text'] for q in row['records']]
    length=np.asarray([[u[2] for u in q['calls']] for q in row['records']])
    out={}
    A,Z,_,_=p.design(long,small)
    for label,t in (('H',A),('G',Z)):
        for k,c in t.items():
            unit,n,common=deployment(k)
            out[label+'.'+k]=dict(read=768.,select=unit*n,visual=768.+unit*n,
                fixed_reuse=(384. if common else 768.)+unit*n,
                selector_calls=n,selector_rows=n*2,selector_text=float(np.mean(words)*n),
                reader_text=float(sum(text)/2),generated=float(2*(length*c).sum()))
    return out


def aggregate(items):
    return {k:{v:float(np.mean([b[k][v] for b in items])) for v in items[0][k]} for k in items[0]}


def orientation(views):
    result={}
    for width in ('large','small'):
        q=[x for g in views for x in g['questions']]
        hits=ties=zeros=0
        gaps=[];signed=[]
        for item in q:
            a,b=item['scores'][width]
            pick=int(a<b)
            assert item[width]==pick and max(a,b)<=0
            assert len(item['targets'])==1
            target=item['targets'][0]
            hits+=int(pick==target)
            ties+=int(a==b)
            zeros+=int(not pick)
            gaps.append(abs(a-b))
            signed.append((a-b)*(1-2*target))
        result[width]=dict(questions=len(q),hits=hits,ties=ties,slot0=zeros,
                          mean_abs_gap=float(np.mean(gaps)),target_minus_other=float(np.mean(signed)))
    return result
