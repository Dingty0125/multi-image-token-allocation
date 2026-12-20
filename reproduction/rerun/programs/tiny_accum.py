"""CPU structural checks on a random tiny network. Outputs are discarded, never study evidence."""
from pathlib import Path
import os,sys,torch,json
from transformers import AutoConfig,AutoProcessor,Qwen2_5_VLForConditionalGeneration
from vtc.engine import Engine
from vtc.data import MODELS,root_for
@torch.inference_mode()
def main():
    assert os.getenv('HF_HUB_OFFLINE')=='1'
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(261349)
    cache=Path(sys.argv[1])
    folder=root_for(cache,MODELS['3b'])
    e=Engine.__new__(Engine)
    e.proc=AutoProcessor.from_pretrained(folder,use_fast=False,local_files_only=True)
    e.tokenizer=e.proc.tokenizer
    cfg=AutoConfig.from_pretrained(folder,local_files_only=True)
    v=cfg.vision_config;t=cfg.text_config
    v.hidden_size=64;v.intermediate_size=96;v.out_hidden_size=256;v.depth=2;v.fullatt_block_indexes=[0,1];v.num_heads=4
    t.hidden_size=256;t.num_attention_heads=2;t.num_key_value_heads=1;t.num_hidden_layers=2;t.intermediate_size=256
    if hasattr(t,'head_dim'):t.head_dim=128
    if getattr(t,'layer_types',None) is not None:t.layer_types=t.layer_types[:t.num_hidden_layers]
    cfg._attn_implementation='sdpa'
    t._attn_implementation='sdpa'
    e.net=Qwen2_5_VLForConditionalGeneration(cfg).cpu().to(torch.bfloat16).eval()
    e.device=torch.device('cpu')
    e.image_id=cfg.image_token_id
    e.eos=[e.tokenizer.eos_token_id]
    from one_gallery import One
    import tail_reader,tail_checks,split_reference
    from tail_design import supports,MODES,WIDTHS
    from polar_design3 import layout
    from accum_run import guarded,additional,precision,compare
    tail_reader.CAP=tail_checks.CAP=split_reference.CAP=2
    h,w=layout('cord')
    x=torch.randn(h*w*2,256,dtype=torch.bfloat16)
    qs=[One(e,x,h,w,q) for q in ('What is the total?', 'How many items appear on the left?')]
    weights=torch.rand(2,384).tolist()
    logs=[]
    def event(phase,**kw):logs.append((phase,kw))
    def quiet(*a,**kw):pass
    def reject(f):
        try:f()
        except AssertionError:return
        raise ValueError('accepted corruption')
    for k in WIDTHS:
        plans=[supports(weights,k,d) for d in MODES]
        precision(True)
        with guarded(e.net,event) as seen:
            reject(lambda:precision(True))
            out=tail_checks.measured(qs,plans,quiet)
            z=tail_checks.development(qs[0],plans,out,True,quiet)
            extra=additional(qs[0],plans,weights,z,event,cap=2)
            assert [len(a['records']) for a in extra]==[8,8,2]
            original=extra[0]['tokens'][0][0]
            extra[0]['tokens'][0][0]=original+1
            reject(lambda:compare(extra[0],z['native'][0]))
            assert seen[0]>100
        assert logs[-1]==('restored',dict(reduced=True,calls=seen[0]))
        assert [k for k,v in logs]==['guarded','matched','matched','matched','restored']
        print('PASS',k,seen[0])
        logs.clear()
        precision(True)
    def wrong():
        with guarded(e.net,event):precision(True)
    reject(wrong)
    assert logs[-1]==('restored',dict(reduced=True,calls=0))
    precision(True)
    print('PASS')


if __name__=='__main__':main()
