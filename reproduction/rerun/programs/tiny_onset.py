"""CPU structural checks on a random tiny network. Outputs are discarded, never study evidence."""
from pathlib import Path
import os,sys,torch,json
from transformers import AutoConfig,AutoProcessor,Qwen2_5_VLForConditionalGeneration
from vtc.engine import Engine
from vtc.data import MODELS,root_for
@torch.inference_mode()
def main():
    if not __debug__:raise RuntimeError("enable assertions")
    assert os.getenv('HF_HUB_OFFLINE')=='1'
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(261398)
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
    from copy import deepcopy
    import tail_reader
    from onset_grid import matching_directions, compare_tensors
    from onset_spec import configuration, check_layout
    from onset_run import measure, guarded, precision
    from tail_design import supports
    from polar_design3 import layout
    tail_reader.CAP=2
    h,w=layout('cord')
    x=torch.randn(h*w*2,256,dtype=torch.bfloat16)
    qs=[One(e,x,h,w,q) for q in ('What is the total?', 'How many items appear on the left?')]
    weights=torch.rand(2,384).tolist()
    settings=configuration()
    logs=[]
    def event(phase,**kw):logs.append((phase,kw))
    def reject(f):
        try:f()
        except AssertionError:return
        raise ValueError('accepted corruption')
    original=[[supports(weights,k,d) for d in (0,1)] for k in (96,384)]
    precision(True)
    with guarded(e.net,event) as seen:
        copies=[{} for _ in settings]
        recorded=measure(qs,original,settings,event,cap=2,captures=copies)
        for kind in ("prefix","logits"):
            clean=copies[0][kind]
            edited=[v.clone() for v in clean]
            focus=edited[-1][15]
            if kind=="logits":
                top=focus.topk(2)
                focus[focus.argmin()]-=1.
                after=focus.topk(2)
                assert torch.equal(top.values,after.values) and torch.equal(top.indices,after.indices)
            else:
                focus[0,0,0]+=1.
            reject(lambda:compare_tensors(clean,edited,"failure test"))
        checks=measure(qs,original,settings,event,weights,recorded,2,copies)
        assert all(not r for r in copies) and sum(v=="prompt" for v,z in logs)==18
        assert all(r["repeated_tensors"]==4 and r["repeated_rows"]==16 and r["repeated_logits"]==r["logits"] for r in checks)
        assert len(checks)==6 and all(len(a["records"])==16 for a in checks)
        reject(lambda:precision(True))
        bad=deepcopy(recorded[1])
        bad["outputs"][0]["answers"][0]["tokens"][0]+=1
        reject(lambda:matching_directions(recorded[0],bad))
        plan=deepcopy(settings[1])
        plan["rows"][4]["prefix"][1]+=1
        reject(lambda:check_layout(original[0][1],plan))
        bad=deepcopy(original[0][1])
        bad["physical"][2]["values"][0]=1000
        reject(lambda:check_layout(bad,settings[1]))
        assert seen[0]>0
    assert logs[-1]==('restored',dict(reduced=True,calls=seen[0]))
    assert sum(v=='saved' for v,z in logs)==6
    assert sum(v=='checked' for v,z in logs)==6
    precision(True)
    print(json.dumps(dict(checked=len(checks),rows=16*len(checks),synthetic=True,
                          device="cpu",forwards=seen[0],corruptions=6)))
    print("PASS")


if __name__=='__main__':main()
