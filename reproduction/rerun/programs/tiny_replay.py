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
    from polar_design3 import layout
    from tail_design import supports,MODES
    from tail_reader import Embeddings,Guard
    from operand_diagnostic import Capture,reduction,reduced,layout as geometry
    from split_reference import independent,run_ref,assemble
    import tail_reader,split_reference
    tail_reader.CAP=split_reference.CAP=2
    h,w=layout('cord')
    ph=torch.randn(h*w*2,256,dtype=torch.bfloat16)
    b=One(e,ph,h,w,'How many items were purchased?')
    weights=torch.rand(2,384).tolist()
    logs=[]
    def keep(stage,q):logs.append(stage)
    def reject(test):
        try:test()
        except AssertionError:return
        raise RuntimeError('corruption was accepted')
    assert reduced()
    with reduction(False):
        assert not reduced()
    assert reduced()
    for k in (96,384):
        core=[]
        for d in MODES:
            plan=supports(weights,k,d)
            r,a,c=independent(weights,k,d)
            assert a==[t['keep'] for t in plan['physical']] and c==[t['values'] for t in plan['physical']]
            wrapped=Embeddings(b,plan['physical'])
            bank=Guard(wrapped,a)
            core.append(r)
            tap=Capture(7) if k==96 and d else None
            answer=run_ref(b,a,c,bank,wrapped,keep,cap=2,capture=tap)
            assert answer['calls']==3
            if tap:
                q=tap.report()
                assert len(q['records'])==16
                one=e.net.model.language_model.layers[0].self_attn.q_proj
                x=torch.randn(8,40,256,dtype=torch.bfloat16)
                z=[(one,y,one(y)[7],geometry(y)) for y in [x,x[:,:20].contiguous(),x[:,20:].contiguous()]]
                v=tap.replay(z,torch.ones(40,dtype=torch.bool))
                assert v['rows']==40 and v['restored']
            new=[t[:] for t in c]
            new[0][0]=new[0][1]
            reject(lambda:run_ref(b,a,new,bank,wrapped,keep,cap=2))
            bank.p[0,1,2]+=1
            reject(lambda:run_ref(b,a,c,bank,wrapped,keep,cap=2))
        state=Guard(b,core)
        run_ref(b,core,core,state,b,keep,cap=2)
        print('matched',k,len(logs),flush=True)
    assert logs==['matched']*6
    print('PASS',flush=True)


if __name__=='__main__':main()
