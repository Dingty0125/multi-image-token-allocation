"""Descriptive regrading after removing one final ASCII period from both sides."""
import argparse
import gzip,json
from pathlib import Path
import numpy as np
from . import page_onset as base


def levels(data,which,groups):
    z=base.summary(data,groups)
    points=z["points"]
    return dict(positive=z["positive"]["records"],groups=z["positive"]["components"],
                gain=points["gain"],P=points["P"],Q=points["Q"],delta=points["delta"],
                joint=int((data[:,1]>0).sum()),on_original=int((which&(data[:,1]>data[:,0])).sum()))


def analyze(root=base.DATA):
    slots=base.preview.replay(root/"preview.json.gz")
    modified=json.loads(gzip.decompress((root/"page_period.json.gz").read_bytes()))
    assert set(modified)==set(base.KEYS)
    output={}
    for key in base.KEYS:
        tags,values,_,_=base.read(root,key,slots)
        rows=modified[key]
        assert [tuple(r[k] for k in base.FIELDS) for r in rows]==tags
        group=np.array(tags)[:,0]
        x={}
        for label in ("score","exact","period","rescued"):
            data=np.array([r[label] for r in rows])
            assert np.isin(data,[0,1]).all() if label!="score" else ((data>=0)&(data<=1)).all()
            x[label]=base.orient(data,slots)[0]
        assert np.array_equal(x["score"]==1,x["exact"])
        original=base.orient(values["score"],slots)[0]
        binary=base.orient(values["exact"],slots)[0]
        assert (x["rescued"]<=x["period"]).all() and (x["rescued"]+binary<=1).all()
        use=original[:,1]>original[:,0]
        def counts(mask):
            return dict(n=int(mask.sum()),exact=int(binary[mask,1].sum()),
                        terminal=int(x["period"][mask,1].sum()),rescued=int(x["rescued"][mask,1].sum()))
        output[key]=dict(all=counts(np.ones(834,dtype=bool)),gains=counts(use),
                         original={k:levels(v,use,group) for k,v in (("score",original),("exact",binary))},
                         normalized={k:levels(x[k],use,group) for k in base.GRADES})
    return output


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=base.DATA)
    print(json.dumps(analyze(p.parse_args().data),sort_keys=True,allow_nan=False,indent=2))
