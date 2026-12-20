"""Offline CPU-only verification of original question strings and synthetic reader behaviors."""
from pathlib import Path
import argparse,os,json
import torch
from PIL import Image
from transformers import AutoConfig, Qwen2_5_VLForConditionalGeneration
from vtc.engine import Engine
from vtc.data import MODELS,root_for
import document_run as scan
from document_check import Tokenizer
from window_selector import question_key
from probe import fingerprint
import fetch_design as d
import fetch_inventory as inventory
from fetch_reader import read,setting,guarded


def model(cache,e):
    folder=root_for(cache,MODELS['3b'])
    cfg=AutoConfig.from_pretrained(folder,local_files_only=True)
    v=cfg.vision_config
    t=cfg.text_config
    assert (t.num_hidden_layers,t.hidden_size,t.num_key_value_heads)==(36,2048,2)
    v.hidden_size=64
    v.intermediate_size=96
    v.out_hidden_size=256
    v.depth=2
    v.fullatt_block_indexes=[0,1]
    v.num_heads=4
    t.hidden_size=256
    t.num_attention_heads=2
    t.num_key_value_heads=1
    t.num_hidden_layers=2
    t.intermediate_size=256
    if hasattr(t,'head_dim'):t.head_dim=128
    if getattr(t,'layer_types',None) is not None:t.layer_types=t.layer_types[:2]
    cfg._attn_implementation='sdpa'
    t._attn_implementation='sdpa'
    obj=Engine.__new__(Engine)
    obj.proc=e.proc
    obj.tokenizer=e.tokenizer
    obj.net=Qwen2_5_VLForConditionalGeneration(cfg).cpu().to(torch.bfloat16).eval()
    obj.device=torch.device('cpu')
    obj.image_id=cfg.image_token_id
    obj.eos=list(d.EOS)
    return obj


def check_collector(e,vectors,images,text,visible,ranks):
    """End-to-end CPU fixture from page tuples through the stock processor."""
    from unittest.mock import patch
    from time import perf_counter
    import fetch_run as runner
    from fetch_reader import prepare

    assert d.LIMIT==2 and not torch.cuda.is_available()
    assert images[0] is not images[1] and images[0].getpixel((0,0))!=images[1].getpixel((0,0))
    original=e.proc
    try:
        original.image_processor.fetch_images(tuple(images))
    except TypeError as exc:
        assert 'tuple' in str(exc)
    else:raise AssertionError('expected original processor to reject a tuple')

    class Ordered:
        def __init__(self,expected):
            self.expected=expected
            self.calls=[]

        def __getattr__(self,k):
            return getattr(original,k)

        def __call__(self,*args,**kwargs):
            actual=kwargs['images']
            assert type(actual) is list and len(actual)==2
            assert all(x is y for x,y in zip(actual,self.expected,strict=True))
            out=original(*args,**kwargs)
            self.calls.append((out.input_ids.tolist(),out.image_grid_thw.tolist()))
            return out

    def record(j,side,key,value):
        assert j==0
        order.append((side,key))

    def synthetic(engine,iterator,base,needed,dev):
        # The only replaced computation is the page encoder. Use the same collector as on device.
        assert engine is e and dev and needed=={0,1}
        got=list(iterator)
        assert len(got)==2 and all(x is y for x,y in zip(got,pictures,strict=True))
        return {j:(vals[j],got[j],idx[j]) for j in (0,1)},[]

    for first in (0,1):
        ids=[first,1-first]
        vals=tuple(vectors[i] for i in ids)
        pictures=[images[i] for i in ids]
        idx=tuple(ranks[i] for i in ids)
        spy=Ordered(pictures)
        request=dict(visible=visible,original=dict(scores=[-2.,-1.],rank=[1,0]))
        base=dict(queries=[request],pixels=['sample-a','sample-b'])
        order=[]
        try:
            e.proc=spy
            with patch.object(runner,'now',perf_counter),patch.object(runner,'materialize',synthetic):
                obj=runner.collect(e,iter(pictures),[text],base,True,record)
            assert len(spy.calls)==2
            keys=['warm','repeat0','repeat1','repeat2','ordinary','independent','prefix','suffix','single','math','unforced']
            assert order==[(side,key) for side in (1,0) for key in keys]
            row,=obj['inputs']
            assert row['pair']==[0,1] and row['winner']==1
            for side,cell in zip((1,0),row['cells'],strict=True):
                # The ordinary list path and the collector's tuple give exactly the same computation.
                assert read(e,vals,pictures,text,visible,idx,side)==cell['ordinary']
                assert cell['ordinary']['winner']==side
            _,identity=prepare(e,vals,pictures,text,visible,True)
            assert all(t['controlled']['identity']==identity for t in row['cells'])
            assert len(spy.calls)==3 and spy.calls[0]==spy.calls[1]==spy.calls[2]
        finally:
            e.proc=original
        assert e.proc is original and setting(True)
    print('COLLECTOR_OK tuple_rejected orders=2 sides=2 list_ids grids images ordinary',flush=True)


def test(e):
    # Limit only for this disposable CPU network, before any real reader process.
    assert d.LIMIT==32
    d.LIMIT=2
    flags={}
    try:
        with guarded(e,flags):
            setting(False)
            raise LookupError('injected')
    except LookupError:
        assert flags==dict(initial=True,reader=False,restored=True,forwards=0)
    vectors=torch.randn(2,768,256,dtype=torch.bfloat16).unbind(0)
    assert isinstance(vectors,tuple) and len(vectors)==2
    images=[Image.new('RGB',(672,896),c) for c in ('white','black')]
    text='Which date appears below the subtotal?'
    visible=question_key(e,text)
    prompt=inventory.prompt(e,text,visible)
    ranks=[torch.randperm(768).tolist() for _ in range(2)]
    for s in (0,1):
        record=[]
        out=read(e,vectors,images,text,visible,ranks,s,stock=True,event=lambda key,v:record.append(key))
        assert record==['ordinary','independent','prefix','suffix','single','math','unforced']
        assert all(out['identity'][k]==v for k,v in prompt.items())
        alt=read(e,vectors,images,text,visible,ranks,s)
        assert out['output']==alt['output'] and out['meta']==alt['meta']
        assert out['output']['check']['active'][-1]==([0,384] if s else [384,0])
        assert len(out['output']['answers'])==len(out['checks']['single']['outputs'])==21
        assert all(a['generated']<=2 for a in out['output']['answers'])
    assert setting(True)
    check_collector(e,vectors,images,text,visible,ranks)
    d.LIMIT=32


@torch.inference_mode()
def main(args):
    assert os.environ.get('HF_HUB_OFFLINE')=='1' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(261365)
    e=Tokenizer(args.cache)
    from document_source import checked_inputs,load
    from mp_public import ROOT,DB,valid
    for file,spec in DB['files'].items():assert valid(ROOT/file,spec)
    for i in checked_inputs(args.root):assert len(load(args.root,i))>0
    ids={}
    for mode,name in d.PARENT.items():
        dev=mode=='dev'
        meta=scan.read(scan.IDENTITY)
        assert scan.read(Path(name)/'spec.json')['inputs']==fingerprint(scan.IDENTITY)
        expected={k:meta['rows'][k+('_pilot' if dev else '')] for k in d.PANELS}
        data=inventory.groups(args.root,expected,dev)
        ids[mode]=inventory.recover(e,data,expected,mode)
        del data
    test(model(args.cache,e))
    print(json.dumps(dict(cpu='PASS',ids=ids,sources={k:fingerprint(k+'.py')
                           for k in (*inventory.ADD,'fetch_cpu')}),sort_keys=True),flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--root',type=Path,default=Path('public-long'))
    main(parser.parse_args())
