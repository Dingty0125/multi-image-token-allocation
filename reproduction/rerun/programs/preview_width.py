"""Regenerate the two candidate likelihoods and evaluate the frozen half-width selector."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import os
import time
import torch
import transformers
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from native_pairs2 import load_docs,read
from native_pairs_design import selection,subset,masks
from mp_design import H,W,PROMPT
from mp_index import DB
from mp_run import resize
from mp_vision import vision
from query_page import likelihood
from cord_pack import bits
from probe import fingerprint,save_json


def replay(e,blobs,questions,metadata,previous,smoke):
    enc=[vision(e,resize(b),smoke) for b in blobs]
    weights=[v[1].tolist() for v in enc]
    values=torch.cat([v[0] for v in enc])
    visual=[bits(v[0]) for v in enc]
    assert len(values)==1536 and weights==metadata['weights'] and visual==metadata['visual']
    long=masks(weights)['preview']
    short=[sorted(sorted(row,key=lambda i:(-w[i%768],i))[:96]) for row,w in zip(long,weights,strict=True)]
    rows=[]
    for (qid,text),old in zip(questions,previous,strict=True):
        h=sha256(text.encode()).hexdigest()
        assert old['qid']==qid and old['question_sha']==h and text.strip()
        original=likelihood(e,values,long,H,W,text.strip(),PROMPT,smoke)
        assert original==old['signals']['ll'],(qid,'selector drift')
        small=likelihood(e,values,short,H,W,text.strip(),PROMPT,smoke)
        assert original['visual']==384 and small['visual']==192
        for name in ('prefix','extra_text','steps','aligned'):
            assert small[name]==original[name]
        rows.append(dict(qid=qid,question_sha=h,large=original,small=small))
    return dict(visual=visual,short=short,long=long,questions=rows)


@torch.inference_mode()
def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--cache',type=Path,required=True)
    args.add_argument('--out',type=Path,required=True)
    args.add_argument('--source',required=True)
    args.add_argument('--offset',type=int,default=0)
    args.add_argument('--limit',type=int,default=0)
    args.add_argument('--smoke',action='store_true')
    a=args.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.source==('mppsm3' if a.smoke else 'mppeval3')
    assert a.offset==0 and a.limit==int(a.smoke)
    src=Path(a.source)
    old=read(src/'spec.json')
    assert old['model']=='3b' and old['revisions']==data.REVISIONS and old['selector']==PROMPT
    assert old['smoke']==a.smoke and old['split']==('dev' if a.smoke else 'eval')
    for f,h in old['sources'].items():
        assert Path(f).name==f and f.endswith('.py')
        pkg=Path(data.__file__).parent if f in ('data.py','diversity.py','engine.py') else Path('.')
        assert fingerprint(pkg/f)==h
    ver=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    assert all(old['versions'][k]==v for k,v in ver.items())
    manifest=Path('mp_data/index.json')
    index=read(manifest)
    assert index['dataset']==DB and old['index']==fingerprint(manifest)
    assert all(fingerprint(f)==h for f,h in index['sources'].items())
    cohort=selection(index['rows'],a.smoke,0,a.limit)
    n=len(subset(cohort))
    assert n==old['questions'] and len(cohort)==old['blocks']
    sources=dict(old['sources'],**{'preview_width.py':fingerprint(Path(__file__))})
    spec=dict(source=a.source,model='3b',split=old['split'],offset=0,limit=a.limit,smoke=a.smoke,
              dataset='mp',blocks=len(cohort),questions=n,versions=ver,origin=fingerprint(src/'spec.json'),
              sources=sources,per_page=[192,96],selector=PROMPT,index=old['index'])
    print(json.dumps(spec),flush=True)
    a.out.mkdir(exist_ok=True)
    path=a.out/'spec.json'
    if path.exists():assert read(path)==spec
    else:save_json(path,spec)
    blobs,queries=load_docs(cohort)
    e=Engine(root_for(a.cache,MODELS['3b']))
    start=time.perf_counter()
    done=total=0
    for i,block in enumerate(cohort):
        name=f'{i:04d}.json'
        parent=read(src/name)
        signature=fingerprint(src/name)
        assert block['key']==parent['key']
        dest=a.out/name
        size=len(subset([block]))
        if dest.exists():
            x=read(dest)
            assert x['key']==block['key'] and x['parent']==signature
            total+=size
            continue
        then=time.perf_counter()
        galleries=[]
        for gallery,anchor in zip(block['galleries'],parent['galleries'],strict=True):
            assert gallery['pages']==anchor['pages']
            requests=[(q['qid'],queries[q['qid']]) for q in gallery['items']]
            saved=replay(e,[blobs[p] for p in gallery['pages']],requests,anchor['metadata'],anchor['questions'],a.smoke)
            assert saved['long']==anchor['plan']['preview']
            galleries.append(saved)
        save_json(dest,dict(key=block['key'],parent=signature,galleries=galleries,seconds=time.perf_counter()-then))
        done+=size
        total+=size
        elapsed=time.perf_counter()-start
        print(json.dumps(dict(block=i+1,total_blocks=len(cohort),seconds=round(elapsed,2),
               questions=total,total=n,remaining=round(elapsed/done*(n-total)),
               peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    assert total==n
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
