"""Untimed certificate on the first timing group. Inspect all layers before the three cache updates."""
import argparse
from pathlib import Path
import json
import os
import torch
from preview_execution import (read,features,select,inputs,reader_ids,procedure,METHODS,
                               H,W,One,cue,resize,Engine,root_for,MODELS,fingerprint,tasks)


def payload(cache,limit):
    count=0
    assert len(cache.layers)==36
    for layer in cache.layers:
        for t in (layer.keys,layer.values):
            assert t.shape[0]==1 and t.ndim==4 and t.shape[-2]>=limit and t.dtype==torch.bfloat16
            count+=t[...,:limit,:].numel()*t.element_size()
    assert count==36864*limit
    return count


@torch.inference_mode()
def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--cache',type=Path,required=True)
    p=args.parse_args()
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    torch.set_num_threads(2)
    f=Path('mp_data/index.json')
    assert fingerprint(f)==read(Path('mpdev3/spec.json'))['index']
    cohort=tasks(read(f)['rows'],'dev',limit=1)
    idx,(raw,text)=next(inputs(cohort,True))
    assert idx==0 and cohort[0]['key']==read(Path('mpdev3/0000.json'))['key']
    e=Engine(root_for(p.cache,MODELS['3b']))
    images=list(map(resize,raw[:2]))
    values,w,orders=features(e,images,True)
    b=One(e,values,H,W,cue(text.strip()),images,True)
    choices={k:select(e,values,orders,k,text)['rank'][0] for k in (192,384)}
    records={}
    for name in METHODS:
        k,charge=procedure(name)
        ids=reader_ids(name,orders,choices.get(charge))
        packed=(b.x,b.pos) if ids is None else b.sparse([ids])
        state=e.prefill(packed)
        n=k+len(b.non)
        cache=state[1]
        assert all(t.keys.shape[-2]==t.values.shape[-2]==n for t in cache.layers)
        count=payload(cache,n)
        frozen=[(t.keys.clone(),t.values.clone()) for t in cache.layers]
        result=e.decode(state,4,fixed=True)
        assert result.shape==(1,4)
        assert payload(cache,n)==count
        for t,(key,value) in zip(cache.layers,frozen,strict=True):
            assert t.keys.shape[-2]==t.values.shape[-2]==n+3
            assert torch.equal(t.keys[:,:,:n],key) and torch.equal(t.values[:,:,:n],value)
        records[name]=dict(reader=k,prefill=n,bytes=count,added=payload(cache,n+3)-count)
    print('PAYLOAD_OK',json.dumps(dict(source=fingerprint(Path(__file__)),layers=36,records=records),sort_keys=True))


if __name__=='__main__':main()
