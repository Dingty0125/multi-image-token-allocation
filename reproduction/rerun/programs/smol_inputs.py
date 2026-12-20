"""Alternate model. No code from the model repository is executed."""
from pathlib import Path
from collections import Counter
from transformers import AutoProcessor
from vtc.data import grid_image
from bundle_design import tasks,FORMATS,prompts,proof
from bundle_pack import user_template,parse_one
import torch,json

REPO='HuggingFaceTB/SmolVLM2-2.2B-Instruct'
REV='be92141c8d0ceb98596a923c308ac2bbb4a7c466'
ROOT=Path('assets')/REPO/REV

def processor(size=768):
    proc=AutoProcessor.from_pretrained(ROOT,local_files_only=True,trust_remote_code=False,use_fast=False)
    proc.image_processor.size={'longest_edge':size}
    proc.image_processor.do_image_splitting=True
    assert proc.image_seq_len==81
    return proc

def smol_load(e,pair,panels,fmt):
    statements=prompts(pair,panels,fmt)
    strings=[user_template(e,s,panels) for s in statements]
    images=[grid_image(i.image()) for i in pair[:panels]]
    assert len({im.size for im in images})==1
    bp=e.proc(text=strings[:1],images=[images],return_tensors='pt',padding=False)
    enc=lambda s:e.proc.tokenizer(s,add_special_tokens=False).input_ids
    ids=[enc(s) for s in statements]
    p=proof(ids,fmt)
    ix=bp.input_ids[0].tolist()
    ident=e.proc.tokenizer.convert_tokens_to_ids('<image>')
    n=ix.count(ident)//panels
    assert n%81==0 and n*panels==ix.count(ident) and n>0
    assert n*panels==81*bp.pixel_values.shape[1] and bp.attention_mask.min()==1
    start=next(i for i in range(len(ix)) if ix[i:i+len(ids[0])]==ids[0])
    end=start+len(ids[0])
    assert all(z!=ident for z in ix[start:])
    raw=[enc(t) for t in strings]
    for j,text in enumerate(ids):
        assert raw[j][-(len(ix)-start):]==text+ix[end:]
        assert parse_one(statements[j])==p['resolved'][j]
    all_idx=torch.tensor([ix[:start]+t+ix[end:] for t in ids])
    return bp,dict(input_ids=all_idx,l=start,r=end,n=n,proof=p,ids=ids,ident=ident,
                    strings=statements,original_size=list(images[0].size))

def check(cache):
    from types import SimpleNamespace
    e=SimpleNamespace(proc=processor())
    print(type(e.proc),e.proc.image_seq_len)
    for panels in (1,2):
        sizes=Counter();buttons=[]
        for t,(name,hw,cases) in enumerate(tasks(cache,'dev',panels,limit=4)):
            for pair in cases[:1]:
                bp,d=smol_load(e,pair,panels,FORMATS[t])
                sizes[d['n']]+=1
                buttons.append(d['proof']['switches'])
        print(panels,sizes,buttons,list(bp.keys()),bp.pixel_values.shape)
    print('CPU OK')
if __name__=='__main__':
    import sys
    check(Path(sys.argv[1]))
