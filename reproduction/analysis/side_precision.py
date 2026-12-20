"""Monte Carlo sensitivity for original one-side interventions and a high-count check."""
import argparse
import json
import numpy as np
from . import sides
from .panels import intervals,resample
from .priced_precision import DRAWS,exact_sd
from .priced_menus import bootstrap_counts

SEED=261216


def matrices(model,field):
    mats=[]
    names=[]
    for letter,domain in zip('hcd',sides.DOMAINS,strict=True):
        src=sides.read(sides.DATA/f'sd{letter}eval{model}.json.gz')
        assert src['dataset']==domain
        cols,n=sides.grouped(src,field,'slot')
        assert n==len(src['examples'])
        main=np.column_stack([cols[t] for t in sides.CONTRASTS])
        extra=np.subtract(cols['target.other_high'],cols['even.other_high'])
        check=np.subtract(cols['target.HH'],cols['target.HL'])-np.subtract(cols['even.HH'],cols['even.HL'])
        assert np.max(abs(extra-check))<1.e-12
        names.extend(domain+'.'+t for t in (*sides.CONTRASTS,'change.other_high'))
        mats.append(np.column_stack([main,extra]))
    assert len(names)==60
    return mats,names


def summarize(mats,names,draws=DRAWS):
    stats=np.zeros((2,draws))
    means=np.concatenate([x.mean(axis=0) for x in mats])
    scales=np.concatenate([exact_sd(x) for x in mats])
    panels=[]
    for mat,seq in zip(mats,np.random.SeedSequence(SEED).spawn(3),strict=True):
        panels.append(resample(mat,np.random.default_rng(seq)))
        rng=np.random.default_rng(seq)
        sd=exact_sd(mat)
        scaled=(mat-mat.mean(axis=0))/np.where(sd>1.e-12,sd,1.)
        scaled[:,sd<=1.e-12]=0.
        for start in range(0,draws,2000):
            sl=slice(start,min(start+2000,draws))
            counts=bootstrap_counts(len(mat),rng,sl.stop-sl.start)
            x=abs(counts@scaled)
            stats[0,sl]=np.maximum(stats[0,sl],x[:,:-1].max(1))
            stats[1,sl]=np.maximum(stats[1,sl],x.max(1))
    assert (stats[1]>=stats[0]).all()
    output={}
    for group,k in enumerate((57,60)):
        crit=float(np.quantile(stats[group],.95))
        ix=[j for j in range(len(names)) if group or not names[j].endswith('change.other_high')]
        assert len(ix)==k
        initial=intervals(means[ix],np.hstack(panels)[:,ix],[names[j] for j in ix])
        scores={}
        changed=[]
        for j in ix:
            name=names[j]
            mu,s=means[j],scales[j]
            x=scores[name]=dict(est=float(mu),se=float(s))
            if s>1.e-12:
                for key,v in [('sim_lo',mu-crit*s),('sim_hi',mu+crit*s)]:
                    x[key]=float(v)
                    if np.sign(v)!=np.sign(initial['scores'][name][key]):
                        changed.append([name,key])
        output[str(k)]=dict(initial=initial,critical=crit,scores=scores,changed=changed)
    return dict(draws=draws,seed=SEED,panels=output)


def report(model,field):
    return summarize(*matrices(model,field))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=int,choices=(3,7),required=True)
    p.add_argument('--exact',action='store_true')
    args=p.parse_args()
    out=report(args.model,'exact' if args.exact else 'score')
    print(json.dumps(out,allow_nan=False))

