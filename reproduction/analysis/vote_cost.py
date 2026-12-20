"""Nested grades for robustness to all assignments of an observed vote histogram."""
from argparse import ArgumentParser
from fractions import Fraction as F
from pathlib import Path
import json
from . import transfer_data as d,selected_cost as prior,vote_audit as local,route_counts as counts


def make(views,cell):
    log=[]
    for v in views:
        c=v['chosen']
        grade=d.answer(v,cell,'default.score')
        log.append(dict(group=v['group'],pages=v['pages'],chosen=list(c),
                        grades=[row[i] for row,i in zip(grade,c,strict=True)]))
    return log


def prefix(units,initial,grades,method):
    todo=local.order(units,method)
    selected=dict(initial)
    cache=[{k:g.minimum(k,initial)[0] for k in local.GOALS} for g in units]
    bounds={k:sum(y[k] for y in cache) for k in local.GOALS}
    def snapshot():return {k:str(x) for k,x in bounds.items()}
    start=snapshot()
    steps={k:(0 if y>0 else None) for k,y in bounds.items()}
    previous=None
    for j,(g,i,t) in enumerate(todo,1):
        if min(bounds.values())>0:break
        previous=snapshot()
        assert (i,t) not in selected
        selected[i,t]=grades[i,t]
        for k in local.GOALS:
            value=units[g].minimum(k,selected)[0]
            delta=value-cache[g][k]
            assert delta>=0
            bounds[k]+=delta
            cache[g][k]=value
            if bounds[k]>0 and steps[k] is None:steps[k]=j
    observed=len(selected)-len(initial)
    solved=min(bounds.values())>0
    if solved:assert observed==max(steps.values())
    else:assert observed==len(todo)
    if previous:assert min(map(F,previous.values()))<=0
    return dict(first=observed if solved else None,read=observed,initial=start,
                separate=steps,before=previous,final=snapshot())


def one(views,cell):
    units,known=local.prepare(make(views,cell))
    cells,truth=prior.inputs(views,cell)
    assert {k:truth[k] for k in known}==known
    at_full={k:sum(g.minimum(k,truth)[0] for g in units) for k in local.GOALS}
    row=counts.cell(views,cell)['fixed']
    assert at_full=={'C-Z':F(row['Cmin'])-F(row['Z']),'J':F(row['Jmin'])}
    recorded=prior.lower(local.log.conditional(cells,{}))
    costs={k:prefix(units,known,truth,k) for k in local.METHODS}
    for result in costs.values():
        for k in local.GOALS:
            assert F(result['initial'][k])<=recorded[k]
            assert F(result['initial'][k])<=F(result['final'][k])<=at_full[k]
    assert [(i,t) for g,i,t in local.order(units,'original')]==[
        (x.row,x.slot) for x in local.log.next_actions(cells)]
    return dict(selected=len(known),missing=len(truth)-len(known),displays=len(units),
                full={k:str(v) for k,v in at_full.items()},orders=costs)


def report(panel,root=d.arrivals.DATA):
    if not __debug__:raise RuntimeError('enable assertions')
    if panel not in prior.PANELS:raise ValueError('use double or triple')
    views=d.loaded(panel,root)
    return dict(panel=panel,results={'.'.join(q):one(views,q) for q in d.CELLS})


if __name__=='__main__':
    cmd=ArgumentParser(description=__doc__)
    cmd.add_argument('panel',choices=prior.PANELS)
    cmd.add_argument('--data',type=Path,default=d.arrivals.DATA)
    args=cmd.parse_args()
    print(json.dumps(report(args.panel,args.data),sort_keys=True,allow_nan=False))
