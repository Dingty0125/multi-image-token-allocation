"""Certified cost of the selected-log audit under the observed grade tables."""
from argparse import ArgumentParser
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
import json
from . import selected_log as s,transfer_data as d

PANELS=('double','triple')


def inputs(views,cell):
    v=[]
    grades={}
    i=0
    for a in views:
        table=d.answer(a,cell,'default.score')
        chosen=a['chosen']
        v.append(dict(group=a['group'],pages=a['pages'],chosen=list(chosen),
                      grades=[row[j] for row,j in zip(table,chosen,strict=True)]))
        if len(chosen)<2:continue
        for row in table:
            for j,y in enumerate(row):grades[i,j]=y
            i+=1
    cells=s.prepare(v)
    assert len(cells)==len(grades)
    return cells,grades


def run_terms(cells,grades):
    return {k:sum(x.w*x.slope(k)*grades[x.row,x.slot] for x in cells) for k in s.TERMS}


def lower(result):
    return {k:F(q['lower']['exact']) for k,q in result['limits'].items()}


def cost(cells,grades,start,term,targets,hindsight=False):
    # Committed ranking of unseen grades depends on slot frequencies, row and recorded weights only.
    sequence=s.next_actions(cells,term)
    def tightening(x,k):
        a=x.w*x.slope(k)
        return a*grades[x.row,x.slot]-min(a,0)
    if hindsight:
        assert targets==(term,)
        sequence.sort(key=lambda x:-tightening(x,term))
    bounds=lower(start)
    seen={}
    previous=None
    for x in sequence:
        if all(bounds[k]>0 for k in targets):break
        previous=dict(bounds)
        seen[x.row,x.slot]=grades[x.row,x.slot]
        for k in s.TERMS:bounds[k]+=tightening(x,k)
    reached=all(bounds[k]>0 for k in targets)
    assert reached or len(seen)==len(sequence)
    assert not previous or any(previous[k]<=0 for k in targets)
    assert bounds==lower(s.conditional(cells,seen))
    return dict(read=len(seen),first=len(seen) if reached else None,initial=[str(lower(start)[k]) for k in targets],
                before=[str(previous[k]) for k in targets] if previous else None,
                final=[str(bounds[k]) for k in targets])


def evaluate(views,cell):
    x,grades=inputs(views,cell)
    table,picks,_=d.table(views,cell=cell,metric='default.score')
    c,o,z,_=d.evaluate(table,picks)
    truth=run_terms(x,grades)
    assert truth=={'O':o,'C-Z':c-z,'O-Z':o-z,'J':2*o-c-z}
    masked=[replace(t,grade=None) for t in x]
    v={'C':s.bound(masked,c),'CZ':s.bound(masked,c,z),
       'selected':s.bound(x),'selectedZ':s.bound(x,None,z)}
    assert lower(v['selected'])==lower(s.conditional(x,{}))
    for result in v.values():
        for k,q in result['limits'].items():
            assert F(q['lower']['exact'])<=truth[k]<=F(q['upper']['exact'])
    for a,b in [('C','CZ'),('C','selected'),('CZ','selectedZ'),('selected','selectedZ')]:
        for k in truth:
            assert lower(v[a])[k]<=lower(v[b])[k]
            assert F(v[a]['limits'][k]['upper']['exact'])>=F(v[b]['limits'][k]['upper']['exact'])
    t=v['selected']
    queries={'majority':cost(x,grades,t,'J',('C-Z','J')),
             'J':cost(x,grades,t,'J',('J',)),
             'best_J':cost(x,grades,t,'J',('J',),True),
             'positive':cost(x,grades,t,'O-Z',('O-Z',)),
             'best_positive':cost(x,grades,t,'O-Z',('O-Z',),True)}
    assert queries['best_J']['read']<=queries['J']['read']<=queries['majority']['read']
    assert queries['best_positive']['read']<=queries['positive']['read']
    return dict(known=len(table),additional=len(x)-len(table),cases=v,queries=queries,
                truth={k:str(v) for k,v in dict(**truth,C=c,Z=z).items()})


def report(panel,root=d.arrivals.DATA):
    assert panel in PANELS
    views=d.loaded(panel,root)
    return dict(panel=panel,results={'.'.join(cell):evaluate(views,cell) for cell in d.CELLS})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('panel',choices=PANELS)
    cli.add_argument('--data',type=Path,default=d.arrivals.DATA)
    a=cli.parse_args()
    print(json.dumps(report(a.panel,a.data),allow_nan=False,sort_keys=True))
