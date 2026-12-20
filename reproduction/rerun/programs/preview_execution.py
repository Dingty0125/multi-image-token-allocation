"""Single 3B reader, no prefix split. Development timing and separate ordinary answer checks."""
from collections import defaultdict
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import time
import torch
import transformers
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from mp_design import H,W,PROMPT,tasks,cue
from mp_index import DB,iterate
from mp_run import resize
from mp_vision import vision
from native_pairs_design import selection,subset
from native_pairs2 import load_docs,read
from one_gallery import One
from cord_pack import bits
from query_page import likelihood
from probe import save_json,fingerprint
from cost_reader import Clock
from preview_design import priority,reader_ids,procedure,permutations,METHODS,REPS


def features(e,images,ranked):
    if not ranked:
        values=torch.cat([e.encode(e.pixels(img)).features.reshape(768,-1) for img in images])
        return values,None,None
    enc=[vision(e,img,False) for img in images]
    w=[v[1].tolist() for v in enc]
    return torch.cat([v[0] for v in enc]),w,priority(w)


def select(e,values,ranks,p,text,smoke=False):
    assert p in (192,384)
    grids=[sorted(order[:p//2]) for order in ranks]
    result=likelihood(e,values,grids,H,W,text.strip(),PROMPT,smoke)
    assert result['visual']==p
    return result


def single_time(e,images,text,name,hashes,reference):
    # No feature tensors survive between repetitions.
    torch.cuda.synchronize(e.device)
    timer=Clock(e)
    k,p=procedure(name)
    v,w,ranks=features(e,images,name!='dense')
    timer.mark('vision')
    b=One(e,v,H,W,cue(text.strip()))
    timer.mark('template')
    choice=select(e,v,ranks,p,text) if p else None
    selected=choice['rank'][0] if choice else None
    ids=reader_ids(name,ranks,selected)
    timer.mark('selection')
    packed=b.sparse([ids]) if ids is not None else (b.x,b.pos)
    timer.mark('pack')
    pf=e.prefill(packed)
    timer.mark('prefill')
    output=e.decode(pf,4,fixed=True)
    timer.mark('decode')
    result=timer.report()
    assert output.shape==(1,4) and output[0,0].item()==pf[0].argmax().item()
    assert torch.isfinite(pf[0]).all()
    assert packed[0].shape[1]==len(b.non)+k
    # The mutable cache contains exactly three additional entries at this point.
    # Compute its payload restricted to the prefill slice after the clock stops.
    length=packed[0].shape[1]
    cache=pf[1]
    assert len(cache.layers)==e.net.config.text_config.num_hidden_layers
    kv=0
    for layer in cache.layers:
        assert layer.keys.shape==layer.values.shape
        assert layer.keys.shape[0]==1 and layer.keys.shape[-2]==length+3
        for x in (layer.keys,layer.values):
            assert x.dtype==torch.bfloat16
            kv+=x[:,:,:length].numel()*x.element_size()
    assert [bits(u) for u in v.split(768)]==hashes
    if w is not None:assert w==reference
    result.update(name=name,reader=k,preview=p,reader_text=len(b.non),kv=kv,
                  preview_text=choice['extra_text'] if choice else 0,
                  route=selected,scores=choice['scores'] if choice else None,
                  output=output[0].tolist(),logits_sha=bits(pf[0]),ids=ids)
    return result


def development(e,raw,text,parent,i):
    assert parent['n']==len(raw)>=4
    images=[resize(b) for b in raw]
    enc=[vision(e,x,False) for x in images]
    assert bits(torch.cat([v[0] for v in enc]))==parent['value_sha']
    assert torch.cat([v[1] for v in enc]).tolist()==parent['weights']
    reference=[v[1].tolist() for v in enc[:2]]
    hashes=[bits(v[0]) for v in enc[:2]]
    del enc
    def run(name):return single_time(e,images[:2],text,name,hashes,reference)
    warm=[]
    if i==0:
        for name in METHODS:
            z=run(name)
            warm.append([name,z['output']])
    repetitions=[[run(name) for name in order] for order in permutations(i)]
    assert len(repetitions)==REPS
    return dict(hashes=hashes,warm=warm,repetitions=repetitions,
                qsha=sha256(text.encode()).hexdigest())


def read_one(e,packed):
    pf=e.prefill(packed)
    assert torch.isfinite(pf[0]).all()
    pair=pf[0][0].float().topk(2).values
    tokens=e.decode(pf,32)
    row,=e.unpack(tokens)
    row.update(margin=float(pair[0]-pair[1]),tokens=tokens[0].tolist())
    assert len(row['tokens'])==row['generated'] and 1<=len(row['tokens'])<=32
    return row


def responses(e,images,requests,previous,anchor,smoke):
    v,w,ranks=features(e,images,True)
    assert w==anchor['metadata']['weights']
    assert [bits(g) for g in v.split(768)]==anchor['metadata']['visual']==previous['visual']
    records=[]
    for (qid,text),d in zip(requests,previous['questions'],strict=True):
        assert qid==d['qid'] and sha256(text.encode()).hexdigest()==d['question_sha']
        short=select(e,v,ranks,192,text,smoke)
        long=select(e,v,ranks,384,text,smoke)
        assert short==d['small'] and long==d['large']
        b=One(e,v,H,W,cue(text.strip()),images,smoke)
        answers={}
        for name in METHODS:
            k,p=procedure(name)
            pick={0:None,192:short['rank'][0],384:long['rank'][0]}[p]
            ids=reader_ids(name,ranks,pick)
            pair=(b.x,b.pos) if ids is None else b.sparse([ids])
            assert pair[0].shape[1]==k+len(b.non)
            answers[name]=dict(ids=ids,pick=pick,**read_one(e,pair))
        records.append(dict(qid=qid,qsha=d['question_sha'],pack=b.checks,reader_text=len(b.non),
                            small=short,large=long,answers=answers))
    return dict(questions=records)


def inputs(cohort,timing):
    if not timing:
        blobs,questions=load_docs(cohort)
        for i,c in enumerate(cohort):
            yield i,[(list(map(resize,[blobs[j] for j in g['pages']])),
                      [(r['qid'],questions[r['qid']]) for r in g['items']]) for g in c['galleries']]
        return
    need=defaultdict(dict)
    for i,c in enumerate(cohort):
        r=c['row']
        need[r['file']][r['index']]=(i,r)
    cases={}
    for r,q,raw in iterate(need):
        i,expected=need[r['file']][r['index']]
        assert expected==r and i not in cases
        cases[i]=(raw,q)
    assert len(cases)==len(cohort)
    for i in range(len(cohort)):yield i,cases.pop(i)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',choices=['mpdev3','pwsm3','pweval3'],required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    torch.set_num_threads(2)
    os.umask(0o077)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.offset==0 and a.limit==int(a.smoke)
    timing=a.source=='mpdev3'
    assert timing or a.smoke==(a.source=='pwsm3')
    src=Path(a.source)
    parent=read(src/'spec.json')
    f=Path('mp_data/index.json')
    index=read(f)
    assert parent['model']=='3b' and parent['index']==fingerprint(f)
    assert index['dataset']==DB and all(fingerprint(k)==h for k,h in index['sources'].items())
    if timing:
        assert parent['blocks']==32 and parent['revisions']==data.REVISIONS
        cohort=tasks(index['rows'],'dev',limit=a.limit)
        total=len(cohort)
    else:
        seed=Path('mppsm3' if a.smoke else 'mppeval3')
        assert parent['source']==seed.name and parent['origin']==fingerprint(seed/'spec.json')
        assert read(seed/'spec.json')['revisions']==data.REVISIONS
        cohort=selection(index['rows'],a.smoke,0,a.limit)
        total=len(subset(cohort))
    for name,h in parent['sources'].items():
        assert name==Path(name).name
        d=Path(data.__file__).parent if name in ('engine.py','data.py','diversity.py') else Path('.')
        assert fingerprint(d/name)==h
    names=('preview_execution','preview_design','native_pairs2','native_pairs_design','native_pairs_pack',
           'cost_reader','cost_design','coverage_reader','coverage_design','natural_design','mass_design',
           'spatial_priority','retained_bank','implicit_design')
    sources=dict(parent['sources'])
    sources.update({n+'.py':fingerprint(n+'.py') for n in names})
    ver=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    assert ver==parent['versions']
    spec=dict(source=a.source,model='3b',split='dev' if timing or a.smoke else 'eval',
              dataset='mp',timing=timing,blocks=len(cohort),questions=total,smoke=a.smoke,offset=0,
              limit=a.limit,versions=ver,sources=sources,origin=fingerprint(src/'spec.json'),
              procedures=list(METHODS),repeats=REPS if timing else 1,index=parent['index'],cap=4 if timing else 32)
    print(json.dumps(spec),flush=True)
    a.out.mkdir(exist_ok=True)
    where=a.out/'spec.json'
    if where.exists():assert not timing and read(where)==spec
    else:save_json(where,spec)
    e=Engine(root_for(a.cache,MODELS['3b']))
    assert e.net.config.text_config._attn_implementation=='sdpa'
    tic=time.perf_counter()
    done=seen=0
    for i,material in inputs(cohort,timing):
        block=cohort[i]
        path=a.out/f'{i:04d}.json'
        ref=read(src/path.name)
        sig=fingerprint(src/path.name)
        assert block['key']==ref['key']
        qty=1 if timing else len(subset([block]))
        if path.exists():
            assert not timing and read(path)['parent']==sig
            seen+=qty
            continue
        start=time.perf_counter()
        if timing:
            assert ref['qid']==block['row']['qid']
            payload=development(e,*material,ref,i)
        else:
            assert ref['parent']==fingerprint(seed/path.name)
            old=read(seed/path.name)
            galleries=[responses(e,img,qs,past,prev,a.smoke)
                       for (img,qs),past,prev in zip(material,ref['galleries'],old['galleries'],strict=True)]
            payload=dict(galleries=galleries)
        save_json(path,dict(key=ref['key'],parent=sig,seconds=time.perf_counter()-start,**payload))
        done+=qty
        seen+=qty
        secs=time.perf_counter()-tic
        print(json.dumps(dict(block=i+1,total_blocks=len(cohort),questions=seen,total=total,
                seconds=round(secs,2),remaining=round(secs/done*(total-seen)))),flush=True)
    assert seen==total
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
