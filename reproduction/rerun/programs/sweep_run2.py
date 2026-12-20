"""Resolve both reader interfaces by fresh measurements on the same pretrained instance."""
from one_gallery import One
from chart_vision import vision
from polar_design3 import layout,base,request
from cord_pack import bits
from sweep_design import all_masks,run_one,ANCHORS,stored
import torch

def verify_pack(b,entry):
    assert b.user==entry['user']
    assert all(b.checks[key]==entry['pack'][key] for key in ('start','end','pos_sha','text_sha','full_len'))

def run(eng,images,source,rows,parent,smoke,record_conflict):
    h,w=layout(source)
    enc=[vision(eng,img,smoke) for img in images]
    vv=[v[0] for v in enc]
    weights=[v[1].tolist() for v in enc]
    assert weights==parent['weights'] and [bits(v) for v in vv]==parent['value']
    orders=[]
    for flip,display in enumerate(parent['orders']):
        assert flip==display['flip']
        t=1-2*flip
        values=torch.cat(vv[::t])
        masks=all_masks(weights[::t])
        result={}
        for mode in ('full','removed'):
            lst=display['prompts'] if mode=='full' else [display['removed']]
            texts=[request(source,rows,j//2,j%2) for j in range(4)] if mode=='full' else [base(source,rows)]
            packed=[]
            for p,entry in zip(texts,lst,strict=True):
                b=One(eng,values,h,w,p,images[::t],smoke)
                verify_pack(b,entry);packed.append(b)
            observed=stored(display,mode)
            def decode(j,idx):
                assert len(idx)==9
                ans=packed[j].decode([masks[i] for i in idx])
                for t0,value in zip(idx,ans,strict=True):
                    old=observed[j].setdefault(t0,value)
                    if old!=value:
                        record_conflict(dict(mode=mode,flip=flip,prompt=j,level=t0,first=old,second=value,
                                             batch=list(idx),outputs=ans,pack=packed[j].checks))
                        raise AssertionError('numerical replay mismatch saved')
                return ans
            if smoke:
                for j,bank in enumerate(stored(display,mode)):
                    check=decode(j,ANCHORS)
                    assert check==[bank[i] for i in ANCHORS]
                first=decode(0,[0,1,2,3,4,5,6,287,288])
                back=decode(0,[288,287,6,5,4,3,2,1,0])[::-1]
                assert first==back and first[0]==stored(display,mode)[0][0]
            result[mode]=run_one(source,rows,display,mode,decode,smoke)
            del packed
        orders.append(result)
    return dict(orders=orders,visual=[bits(v) for v in vv])
