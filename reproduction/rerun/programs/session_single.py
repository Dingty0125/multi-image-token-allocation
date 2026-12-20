"""Repeat the ungraded one-token alignment control at both ends of a clean prompt sequence."""
import argparse, os
from pathlib import Path
import torch
from mp_run import resize
from probe import fingerprint, save_json
from native_pairs2 import read
from window_run import links, reader, material
from window_design import digest
from window_selector import encode_pages
from place_design import population
from session_pack import inspect_scorer
from session_core import scorer, ask
from session_design import masks


def display(e, images, prompts):
    assert len(images)==2 and len(prompts)==4
    v,meta=encode_pages(e,images,True)
    _,selections=masks(meta['weights'])
    choose=selections['small']
    queries=['A']+[r.strip() for r in prompts]
    assert len(set(queries))==5
    passes=[]
    for sequence in (list(range(5)),list(range(4,-1,-1))):
        parent=scorer(e,v,choose)
        rows=[]
        for i in sequence:
            out=ask(e,parent,queries[i],True)
            assert (out['steps']==1)==(i==0)
            item=dict(index=i,values=out)
            if i==0:
                test=inspect_scorer(e,v,choose,'A',parent,out)
                assert test['first']>.99 and test['alignment']<.0001
                item['test']=test
            rows.append(item)
        passes.append(dict(state=parent.finish(),rows=rows))
        del parent
    a,b=passes
    assert a['state']==b['state'] and a['rows']==b['rows'][::-1]
    return dict(visual=meta['visual'],chosen=choose,passes=passes)


@torch.inference_mode()
def main():
    if not __debug__:
        raise RuntimeError('assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    assert not args.out.exists()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    index=Path('mp_data/index.json')
    info=read(index)
    assert all(fingerprint(k)==v for k,v in info['sources'].items())
    groups=population(info['rows'],True)
    original=Path('cssm3')
    cfg=original/'spec.json'
    s=read(cfg)
    meta=links(['cssm3'],'3b',index)
    assert meta['sources']==s['sources'] and s['model']=='3b' and s['smoke']
    assert len(groups)==s['blocks']==1 and s['order']==digest(groups)
    e=reader('3b',args.cache)
    assert sorted(e.eos)==s['eos']
    blobs,texts=material(groups,[])
    result=[]
    for g in groups[0]['galleries']:
        images=[resize(blobs[k]) for k in g['pages']]
        queries=[texts[r['qid']] for r in g['items']]
        result.append(display(e,images,queries))
    assert len(result)==2
    # Compare only after both orders and all new scorings are complete.
    prior=original/'0000.json'
    for x,b in zip(result,read(prior)['galleries'],strict=True):
        assert x['visual']==b['metadata']['visual'] and x['chosen']==b['bank']['small']
        ref=b['scorer'].copy()
        token=ref.pop('single')
        expected=[dict(index=0,values=token['record'],test=token['check'])]
        expected.extend(dict(index=i+1,values=y['scores']['split']) for i,y in enumerate(b['records']))
        assert len(expected)==5 and x['passes'][0]==dict(state=ref,rows=expected)
    save_json(args.out,dict(version=1,program=fingerprint(__file__),spec=fingerprint(cfg),
                            prior=fingerprint(prior),panels=result))
    print('COMPLETE',fingerprint(args.out),flush=True)


if __name__=='__main__':
    main()
