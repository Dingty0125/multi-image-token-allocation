"""Bind the conditional-mixture comparison to the exact emission tables."""
import json
from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
from . import arrival_inputs as base, location_inputs, session_inputs, bank_inputs
from . import mix_laws as law
from .mix_laws import mean

PARTS=('window','locations','sessions','bank')
MENUS=('ratio','one')
DATA=base.DATA


def signed(terms):
    """Coalesce repeated physical actions before allowing a tied or capped grade to move."""
    weights=defaultdict(F)
    grades={}
    for w,(key,t) in terms:
        assert grades.setdefault(key,t)==t
        weights[key]+=w
    result=[F()]*5
    for k,w in weights.items():
        call=grades[k]
        v=F(call[0])
        result[0]+=v*w
        for j,flag in ((1,4),(3,5)):
            if call[3] or call[flag]:
                result[j]+=min(0,w)
                result[j+1]+=max(0,w)
            else:
                result[j]+=v*w
                result[j+1]+=v*w
    return result


def supplier(fetch):
    """Each call identifies a recipient and a possible supplier. Average both display orders."""
    out=[]
    for u in range(119):
        totals=[]
        for partner in (1,2,3):
            terms=[]
            for j in (2*u,2*u+1):
                for i in range(4):
                    for donor in (i,i^partner):
                        k,v=fetch(j,i,donor)
                        terms.append((F(1,16),((j,i,k),v)))
            totals.append(terms)
        h,a,b=totals
        m=[(w/2,k) for w,k in a+b]
        d=signed(h+[(-w,k) for w,k in m])
        values=[signed(terms)[0] for terms in [h,m,a,b]]
        assert values[1]==mean(values[2:]) and values[0]-values[1]==d[0]
        out.append((*values,d))
    return dict(zip(('H','M','M1','M2','boxes'),map(list,zip(*out,strict=True)),strict=True))


def reference(tbl):
    return [x-y for x,y in zip(tbl['H'],tbl['M'],strict=True)]


def baseline(views,m,menu):
    def get(j,i,k):
        v,=views[j]['questions'][i]['readers'][m]['calls'][k]
        return v
    def action(j,i,d):
        arm=menu+str(views[j]['questions'][d]['large'])
        return arm,get(j,i,arm)
    table=supplier(action)
    def avg(f):return mean(f(j,i) for j in range(238) for i in range(4))
    z=table['rivals']=dict(b576=avg(lambda j,i:F(get(j,i,'b576')[0])),
        widen=avg(lambda j,i:mean(F(get(j,i,k)[0]) for k in ('b384','b768'))),
        short=avg(lambda j,i:F(get(j,i,menu+str(views[j]['questions'][i]['small']))[0])))
    z['best']=max(z.values())
    return table


def location(views,rows,tag):
    assert tag in ('E','10','11','01','S')
    def call(j,i,k):return rows[j]['records'][i]['calls'][k]
    def action(j,i,d):
        a,b={'E':(None,d),'S':(d,None),'10':(d,i),'11':(d,d),'01':(i,d)}[tag]
        arm='b384' if a is None else 'ratio'+str(views[j]['questions'][a]['large'])
        if b is not None:arm='r'+str(b)+'.'+arm
        return rows[j]['masks'][arm],call(j,i,arm)
    table=supplier(action)
    def avg(f):return mean(F(call(j,i,f(j,i))[0]) for j in range(238) for i in range(4))
    table['rivals']=dict(Own=avg(lambda j,i:'r'+str(i)+'.b384'),B=avg(lambda j,i:'b384')) if tag=='E' else (
        dict(ShortRI=avg(lambda j,i:f'r{i}.ratio'+str(views[j]['questions'][i]['small']))) if tag in ('10','11') else {})
    return table


def session(views,rows,menu):
    def action(j,i,d):
        k=menu+str(views[j]['questions'][d]['large'])
        return k,rows[j][i]['calls'][k]
    table=supplier(action)
    def avg(f):return mean(F(r['calls'][f(r)][0]) for row in rows for r in row)
    table['rivals']=dict(Wc=avg(lambda r:'b768'),Sc=avg(lambda r:'s'+menu+str(base.chosen(r['scores'],2))))
    return table


def isolated(rows,prior):
    def action(j,i,d):
        k=('first','second')[base.chosen(rows[j][d]['scores'],2)]
        v,=rows[j][i]['calls'][k]
        return k,v
    table=supplier(action)
    table['rivals']=dict(A=mean(F(action(j,i,i)[1][0]) for j in range(238) for i in range(4)),
                         W=mean(F(r['calls']['b768'][0]) for row in prior for r in row))
    return table


def profiles(views,added=None):
    specs=[]
    strength=[]
    for j in range(0,238,2):
        labels=[]
        margins=[]
        for k in (j,j+1):
            g=views[k]
            assert g['group']==j//2 and g['display']==k%2
            for i,q in enumerate(g['questions']):
                assert q['targets']==[i//2^(k%2)]
                labels.extend((q['large'],q['small']))
                if added is not None:labels.append(base.chosen(added[k][i]['scores'],2))
                a,b=map(F,q['scores']['large'])
                margins.append(abs(a-b))
        specs.append(''.join(map(str,labels)))
        strength.append(mean(margins))
    return specs,strength


def prepare(part,root=DATA):
    assert part in PARTS
    views,_=base.read('window',root)
    ref=baseline(views,'3','one')
    added=None
    if part=='window':
        table={m+'.'+menu:baseline(views,m,menu) for m in base.READERS for menu in MENUS}
        assert table['3.one']==ref
    else:
        if part=='locations':
            v,rows,_=location_inputs.read(root)
            table={m+'.'+tag:location(v,rows[m],tag) for m in ('3','7') for tag in ('E','10','11')}
        elif part=='sessions':
            v,_,added,_=session_inputs.read(root)
            table={m:session(v,added,m) for m in MENUS}
        else:
            obj,collections,prior,_=bank_inputs.read(root)
            v=collections['window']
            added=obj['rows']['window']
            table={'isolated':isolated(added,prior)}
        assert profiles(v)==profiles(views)
    specs,strength=profiles(views,added)
    return specs,table,dict(reference=reference(ref),margin=strength)


def report(part,root=DATA):
    if not __debug__:raise RuntimeError('assertions required')
    specs,table,shared=prepare(part,root)
    matched=law.analyze(law.strata(specs),table,shared)
    single=law.analyze([list(range(len(specs)))],table,shared,False)
    return dict(part=part,signature=specs,priorities={k:list(map(str,v)) for k,v in shared.items()},
                matched=matched,pooled=single)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('part',choices=PARTS)
    p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    y=report(args.part,args.data)
    with args.out.open('x') as out:json.dump(y,out,allow_nan=False,indent=2)
