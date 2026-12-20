"""An exact audit of seven aggregate restrictions under one common page decision."""
from argparse import ArgumentParser
from fractions import Fraction as F
from pathlib import Path
import json
from . import transfer_joint as joint,transfer_lp as lp,transfer_data as d

PANELS=('double','triple')
MATCH='equal'
CELLS=joint.NAMES


def problem(label,cols,picks):
    rows,_,_=joint.problem(('J','Answers+Page','Max'),cols,picks)
    if label==MATCH:
        return [[(b+tuple(-z for z in b),v) for b,v in row] for row in rows]
    assert label in CELLS
    return [[(b,(cols[label][i][j][1]-cols[label][i][j][2],))
             for j,(b,_) in enumerate(row)] for i,row in enumerate(rows)]


def verify_choice(label,cols,picks,actual,item):
    data=problem(label,cols,picks)
    anchor,extras,prices,goals=lp.verify(data,item)
    score=joint.vector(cols,anchor,extras)
    diff=[score[k][0]-actual[k][0] for k in joint.FIELDS]
    assert min(diff)>=0
    if label==MATCH:
        assert max(diff)==0
        v=[d.transform(score[k],'J') for k in CELLS]
        assert all(joint.diagnostics(score[k],actual,k,'Jfix')==v[i] for i,k in enumerate(CELLS))
    else:v=[score[label][1]-score[label][2]]
    old=item['audit']
    assert old['values']==list(map(str,v))
    a,b=F(old['lower']),F(old['upper'])
    assert a<=b and b==max(v)
    observed=max(d.transform(actual[k],'J') for k in CELLS) if label==MATCH else actual[label][1]-actual[label][2]
    assert b<=observed
    changed=sum(t!=z for t,z in zip(anchor,picks,strict=True))
    donors=set(i for i,_,_ in extras)
    changed_pure=sum(t!=z and i not in donors for i,(t,z) in enumerate(zip(anchor,picks,strict=True)))
    return dict(lower=str(a),upper=str(b),gap=str(b-a),observed=str(observed),
                constraints=len(prices),responses=len(goals),mixed=len(donors),anchor_changes=changed,
                deterministic_changes=changed_pure,slots_added=len(extras),values=joint.readable(score,actual),
                diagnosis=joint.decision(a,b),exact=a==b)


def path(panel,root):
    return root/'transfer'/('seven-'+panel+'.json.gz')


def run(panel,root=d.arrivals.DATA,search=False):
    assert panel in PANELS and __debug__
    cols,picks=joint.inputs(panel,root)
    actual=joint.vector(cols,picks)
    assert all(actual[k][0]>actual[k][2] for k in CELLS)
    target={} if search else d.arrivals.known.pages.link.read(path(panel,root))
    out={}
    for label in (MATCH,*CELLS):
        if search:target[label]=lp.solve(problem(label,cols,picks),picks)
        out[label]=verify_choice(label,cols,picks,actual,target[label])
    assert set(target)==set(out)
    note=None
    if panel=='triple':
        y=tuple(F(1,3) if k=='Page' else F(1,4) if k=='7.one' else F(0) for k in joint.FIELDS)
        bound=lp.dual(problem('s.ratio',cols,picks),y,(F(1),))
        assert bound<=F(out['s.ratio']['upper'])
        note=str(bound)
    return dict(panel=panel,requests=len(picks),actual=joint.readable(actual,actual),results=out,
                short_certificate=note),target


if __name__=='__main__':
    args=ArgumentParser(description=__doc__)
    args.add_argument('panel',choices=PANELS)
    args.add_argument('--data',type=Path,default=d.arrivals.DATA)
    args.add_argument('--search',action='store_true')
    p=args.parse_args()
    print(json.dumps(run(p.panel,p.data,p.search)[0],sort_keys=True,allow_nan=False))
