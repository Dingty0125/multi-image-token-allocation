"""A simultaneous implication on all eligible inputs, with no division by a measured effect."""
import argparse,json
from pathlib import Path
from . import matched_questions as match

MODELS=match.p.a.MODELS


def bracket(row):
    if 'sim_lo' not in row:return None
    return row['sim_lo'],row['sim_hi']


def implication(total,borrowed,matching,previous):
    """T = R + Q. R > T/2 iff R > Q. Require a positive T as well."""
    match.q.near(total['est'],borrowed['est']+matching['est'])
    match.q.near(matching['est'],previous['est'])
    lower=borrowed['adverse']-matching['favorable']
    upper=borrowed['favorable']-matching['adverse']
    point=borrowed['est']-matching['est']
    assert lower<=point+1.e-12 and point<=upper+1.e-12
    result=dict(margin=point,adverse=lower,favorable=upper,
                flag_survives=bool(total['adverse']>0 and lower>0),
                supported=False,wider_guard=False)
    if all(bracket(v) for v in (total,borrowed,matching)):
        lo=borrowed['sim_lo']-matching['sim_hi']
        hi=borrowed['sim_hi']-matching['sim_lo']
        assert lo<=point<=hi
        result.update(lower=lo,upper=hi,supported=bool(total['sim_lo']>0 and lo>0))
        if bracket(previous):
            guard=borrowed['sim_lo']-max(matching['sim_hi'],previous['sim_hi'])
            result.update(guard=guard,wider_guard=bool(total['sim_lo']>0 and guard>0))
            assert guard<=lo and (not result['wider_guard'] or result['supported'])
    return result


def report(joint,previous):
    data={}
    for grade,z in joint.items():
        t=z['scores']
        parent=previous['panels'][grade+'.distinct']['analysis']['scores']
        cells={}
        for key,row in z['levels'].items():
            a,b,c=(row[k] for k in ('current','other','coin'))
            tot,query,ret=[t[key+'.'+name] for name in match.TERMS]
            match.q.near([a-c,a-b,b-c],[tot['est'],query['est'],ret['est']])
            cells[key]=implication(tot,ret,query,parent[key+'.other'])
            match.q.near(cells[key]['margin'],2*b-a-c)
        assert len(cells)==24
        by_reader={}
        for k in (*MODELS,'all'):
            keys=[name for name in cells if k=='all' or name.startswith(k+'.')]
            assert len(keys)==(24 if k=='all' else 8)
            summary={f:sum(int(cells[name][f]) for name in keys)
                     for f in ('supported','flag_survives','wider_guard')}
            for field in ('lower','guard','adverse','margin'):
                if all(field in cells[r] for r in keys):
                    weakest=min(keys,key=lambda r:cells[r][field])
                    summary[field]=dict(key=weakest,value=cells[weakest][field])
            for contrast in match.TERMS:
                values=[t[r+'.'+contrast]['est'] for r in keys]
                summary[contrast]=dict(low=min(values),high=max(values))
            by_reader[k]=dict(count=len(keys),**summary)
        data[grade]=dict(cells=cells,by_reader=by_reader)
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=match.p.a.DATA)
    args=parser.parse_args()
    src=match.p.report(args.data)
    print(json.dumps(report(match.report(args.data,src),src),indent=2,allow_nan=False))
