"""How much can the rule for mapping votes to credit vary across the photo panel?"""
import json
import numpy as np
from . import onset_votes as v

GROUPS=("panel","pair","target","request")


def grouping(n):
    idx=np.arange(n)
    # The cue and its polarity select a physical image, independently of display order.
    item=(idx//2%2)^(idx%2)
    return (np.zeros(n,dtype=int),idx//8,2*(idx//8)+item,idx)


def extreme(data,group):
    """Shape of data is trial, cutoff, statistic, lower or upper endpoint."""
    blocks=int(group.max())+1
    assert set(group)==set(range(blocks))
    by=np.zeros((blocks,*data.shape[1:]),np.int64)
    np.add.at(by,group,data)
    # Each block can choose one threshold separately for the statistic being bounded.
    lo=by[:,:,:,0].min(axis=1).sum(axis=0)
    hi=by[:,:,:,1].max(axis=1).sum(axis=0)
    return dict(zip(v.NAMES,np.column_stack([lo,hi]).tolist(),strict=True))


def evaluate(votes,flags):
    n=len(votes)
    assert n%8==0 and votes.shape==flags.shape==(n,2,4)
    assert np.array_equal(votes[:,0,::3],votes[:,1,::3])
    assert np.array_equal(flags[:,0,::3],flags[:,1,::3])
    matrices=[[],[]]
    for threshold in range(1,11):
        bits=(votes>=threshold).astype(int)
        x=np.where(flags,-1,bits).reshape(n,8)[:,[0,3,1,2,5,6]]
        grade=v.terms(bits)
        matrices[0].append(np.stack([grade,grade],axis=-1))
        matrices[1].append(np.array([v.row_range(tuple(t)) for t in x.tolist()]))
    values={}
    for label,matrix in zip(("recorded","free"),matrices,strict=True):
        a=np.stack(matrix,axis=1)
        assert a.shape==(n,10,4,2)
        values[label]={}
        previous=None
        for name,groups in zip(GROUPS,grouping(n),strict=True):
            current=extreme(a,groups)
            if previous is not None:
                for key in v.NAMES:
                    l,u=previous[key]
                    assert current[key][0]<=l<=u<=current[key][1]
            values[label][name]=current
            previous=current
    for name in GROUPS:
        for m in v.NAMES:
            x,y=values["recorded"][name][m]
            t,u=values["free"][name][m]
            assert t<=x<=y<=u
    return values


def analyze(root=v.h.DATA):
    raw=v.h.read(root/v.FILE)
    extra=v.h.read(root/v.h.SUPPLEMENT)
    result={}
    for key in v.h.DATASETS[0]:
        grades,votes,flags,_=v.paired(key,root,raw[key],extra[key])
        panel=v.panel(grades,votes,flags)
        item=evaluate(votes,flags)
        assert item["recorded"]["panel"]==panel["envelope"]
        assert item["free"]["panel"]==panel["free"]
        result[key]=item
    return result


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(analyze(),sort_keys=True,allow_nan=False))
