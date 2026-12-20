"""Expand one image by 3N/4 positions while the other keeps its N/8 sites."""
from argparse import ArgumentParser
import json
import numpy as np
from . import assignment
from .rate_limits import lookup
from .panels import intervals,resample

SEED=261241
TERMS=('even','priority','interaction','other','selected-other')


def panel(src,field):
    rows=src['examples']
    selected=np.array([r['slot'] for r in rows])
    # f1 has K=N/4 with coefficient sum N. n4 has K=T=N.
    def use(level,name,reverse=False):
        return [lookup(level,name,j^int(reverse)) for j in (0,1)]
    index=np.array([use('f1','B'),use('f1','M'),use('n4','C'),use('n4','O'),use('n4','C',True)])
    assert index.shape==(5,2) and all(len(set(z))==5 for z in index.T)
    pos=index[:,selected].T
    def collect(k):
        return np.take_along_axis(np.asarray([x[k] for x in rows],dtype=float),pos,axis=1)
    obs=collect(field)
    bad=(collect('tie')+collect('cap'))>0
    even=np.array([-1,0,1,0,0])
    biased=np.array([0,-1,0,1,0])
    other=np.array([-1,0,0,0,1])
    weights=np.stack([even,biased,biased-even,other,even-other]).T
    assert np.all(weights.sum(axis=0)==0)
    positive=weights.clip(min=0)
    negative=weights.clip(max=0)
    left=np.where(bad,0,obs)
    right=np.where(bad,1,obs)
    joined=np.stack((left@positive+right@negative,obs@weights,right@positive+left@negative),axis=-1)
    assert np.all(joined[:,:,0]<=joined[:,:,1]+1.e-12)
    assert np.all(joined[:,:,1]<=joined[:,:,2]+1.e-12)
    return assignment.reduce_groups(joined,rows,src['groups'])


def joint(field='score'):
    labels=[]
    obs=[]
    draws=[]
    for (_,models),seed in zip(assignment.inputs(),np.random.SeedSequence(SEED).spawn(4),strict=True):
        paired=[]
        for src in models.values():
            mat=panel(src,field)
            paired.append(mat[:,:,1])
            obs.extend(mat.mean(axis=0))
            labels.extend(src['name']+'.'+t for t in TERMS)
        draws.append(resample(np.column_stack(paired),np.random.default_rng(seed)))
    assert len(labels)==40
    out=intervals(np.stack(obs)[:,1],np.hstack(draws),labels)
    for k,z in zip(labels,obs,strict=True):
        row=out['scores'][k]
        row.update(flag_min=float(z[0]),flag_max=float(z[2]))
        assert row['est']==z[1]
    return dict(metric=field,seed=SEED,joint=out)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--exact',action='store_true')
    parser.add_argument('--full',action='store_true')
    opt=parser.parse_args()
    v=joint('exact' if opt.exact else 'score')
    if opt.full:
        print(json.dumps(v,allow_nan=False))
    else:
        for k,o in v['joint']['scores'].items():
            print(k,*[round(100*o[y],3) if y in o else None
                      for y in ('est','sim_lo','sim_hi','flag_min','flag_max')])


if __name__=='__main__':
    main()
