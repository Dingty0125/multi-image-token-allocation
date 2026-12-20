"""A finite answer-informed allocation bound under image swaps and complementary questions."""
from argparse import ArgumentParser
import json
import numpy as np
from . import finite_controls, strength
from .panels import intervals, resample
from .strength_precision import check

SEED = 270104
ORDERS = ('both','swap','complement','free')
LEVELS = ('f1','n1','n4')


def distance(target,restricted,unrestricted):
    """Minimum number of request edits to reach the target with binary equal-weight grades."""
    if not all(isinstance(x,int) for x in (target,restricted,unrestricted)):
        raise TypeError('integer counts required')
    if not (target>=0 and unrestricted>=restricted>=0):
        raise ValueError('invalid counts')
    return None if unrestricted<target else max(0,target-restricted)


def invariant(examples):
    """Canonicalize a positive cue to an original image number. Keep cue identity separate."""
    if not examples or len(examples)%8:
        raise ValueError('every pair needs eight requests')
    identity = {}
    for i,row in enumerate(examples):
        group,position = divmod(i,8)
        display,prompt = divmod(position,4)
        cue,negative = divmod(prompt,2)
        if (group,display,prompt)!=(row['group'],row['display'],row['prompt']):
            raise ValueError('request order')
        k = group,cue
        original = row['slot'] ^ display ^ negative
        if original not in (0,1) or identity.setdefault(k,original)!=original:
            raise ValueError('the recorded choices violate swap or complement symmetry')
    return list(identity.values())


def ceilings(grades):
    """Rows ordered as group, display, cue, polarity. Columns are canonical allocation actions."""
    if grades.ndim!=2 or grades.shape[0]%8 or not grades.shape[0] or not grades.shape[1]:
        raise ValueError('incomplete four-request orbits')
    if not np.isin(grades,[0,1]).all():
        raise ValueError('binary grades only')
    x = grades.reshape(-1,2,2,2,grades.shape[-1])
    ans = dict(both=x.sum(axis=(1,3)).max(-1).sum(1),
               swap=x.sum(1).max(-1).sum((1,2)),
               complement=x.sum(3).max(-1).sum((1,2)),
               free=x.max(-1).sum((1,2,3)))
    for mode in ('swap','complement'):
        assert np.all(ans['both']<=ans[mode]) and np.all(ans[mode]<=ans['free'])
    assert np.all(ans['free']<=8)
    return ans


def build(src,field,size):
    if size not in (3,9) or field not in ('score','exact'):
        raise ValueError('unsupported comparison')
    rows = src['examples']
    ids = invariant(rows)
    assert len(ids)==372
    ix = np.arange(len(rows))
    direction = np.asarray([r['slot'] for r in rows])
    grades = np.asarray([r[field] for r in rows],np.int16)
    uncertain = np.logical_or([r['cap'] for r in rows],[r['any_tie'] for r in rows])
    lo = np.where(uncertain,0,grades)
    hi = np.where(uncertain,1,grades)
    readings = (lo,grades,hi)
    def index(level,arm,q,flip):
        choices = [src['columns'].index(f'{level}.{arm}{q}.{d}') for d in [0,1]]
        return np.asarray(choices)[direction ^ flip]
    scores = {}
    details = {}
    for e in LEVELS:
        for own,other in [('C','M'),('M','C')]:
            chosen = index(e,own,14,0)
            neutral = np.full(len(rows),src['columns'].index(e+'.B'),int)
            items = [neutral]
            for q in ((14,) if size==3 else strength.SHARES):
                items.extend(index(e,other,q,d) for d in (0,1))
            table = np.column_stack(items)
            assert table.shape==(1488,size) and not (chosen[:,None]==table).any()
            assert np.all(np.diff(np.sort(table,axis=1),axis=1)>0)
            actual = [v[ix,chosen].reshape(-1,8).sum(1) for v in readings]
            rival = [ceilings(v[ix[:,None],table]) for v in readings]
            target = int(actual[1].sum())
            unrestricted = int(rival[1]['free'].sum())
            for mode in ORDERS:
                name = e+'.'+own+'-U'+other+'.'+mode
                orig = rival[1][mode]
                total = int(orig.sum())
                values = np.column_stack([actual[j]-rival[2-j][mode] for j in range(3)])
                assert (np.diff(values,axis=1)>=0).all()
                assert abs(values[:,1].sum()-(target-total))==0
                scores[name] = values/8
                details[name] = dict(policy=target,ceiling=total,free=unrestricted,
                                     net=target-total,edits=distance(target,total,unrestricted),
                                     free_minus_bound=unrestricted-total)
    assert len(scores)==24
    return list(scores),np.stack(list(scores.values()),axis=1),details


def profile(src,field,precision=False):
    keys,mat,info = build(src,field,9)
    short,other,base = build(src,field,3)
    assert keys==short and (mat<=other).all()
    sample = mat[:,:,1]
    bands = intervals(sample.mean(0),resample(sample,np.random.default_rng(SEED)),keys)
    sensitivity = check(keys,sample,SEED) if precision else None
    for i,k in enumerate(keys):
        row = bands['scores'][k]
        assert abs(1488*row['est']-info[k]['net'])<1.e-9
        row['bounds'] = mat[:,i,[0,2]].mean(0).tolist()
        if sensitivity:
            refined = sensitivity['scores'][k]
            for side in ('sim_lo','sim_hi'):
                assert row.get(side)==refined.get(side+'_original')
    def above(k):
        lo = bands['scores'][k].get('sim_lo',0)
        return lo>0 and (not sensitivity or sensitivity['scores'][k].get('sim_lo',0)>0)
    tests = {}
    for mode in ORDERS:
        low = above('f1.C-UM.'+mode)
        high = above('n4.M-UC.'+mode)
        tests[mode] = dict(low=low,native=above('n1.C-UM.'+mode),high=high,joint=low and high)
    return dict(seed=SEED,tests=tests,measured=info,three=base,intervals=bands,precision=sensitivity)


def report(model,precision=False):
    (src,), = finite_controls.sources(model)
    n = len(invariant(src['examples']))
    return dict(pairs=src['groups'],cues=n,requests=len(src['examples']),model=model,
                **{f:profile(src,f,precision) for f in ('score','exact')})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--model',type=int,choices=(3,7),required=True)
    p.add_argument('--precision',action='store_true')
    p.add_argument('--full',action='store_true')
    a = p.parse_args()
    out = report(a.model,a.precision)
    if a.full:
        print(json.dumps(out,allow_nan=False))
        return
    print('pairs',out['pairs'],'cues',out['cues'],'requests',out['requests'])
    for f in ('score','exact'):
        obj = out[f]
        print(f,obj['tests'])
        for k,item in obj['measured'].items():
            v = obj['intervals']['scores'][k]
            print(k,item['policy'],item['ceiling'],item['edits'],
                  *(round(100*v[t],3) if t in v else None for t in ('est','sim_lo','sim_hi')))


if __name__=='__main__':
    main()

