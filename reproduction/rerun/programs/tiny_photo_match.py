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
    torch.manual_seed(261419)
    cache=Path(sys.argv[1])
    folder=root_for(cache,MODELS['7b'])
    e=Engine.__new__(Engine)
    e.proc=AutoProcessor.from_pretrained(folder,use_fast=False,local_files_only=True)
    e.tokenizer=e.proc.tokenizer
    cfg=AutoConfig.from_pretrained(folder,local_files_only=True)
    v=cfg.vision_config;t=cfg.text_config
    v.hidden_size=64;v.intermediate_size=96;v.out_hidden_size=256;v.depth=2;v.fullatt_block_indexes=[0,1];v.num_heads=4
    t.hidden_size=256;t.num_attention_heads=2;t.num_key_value_heads=1;t.num_hidden_layers=4;t.intermediate_size=256
    if hasattr(t,'head_dim'):t.head_dim=128
    if getattr(t,'layer_types',None) is not None:t.layer_types=t.layer_types[:t.num_hidden_layers]
    cfg._attn_implementation='sdpa'
    t._attn_implementation='sdpa'
    e.net=Qwen2_5_VLForConditionalGeneration(cfg).cpu().to(torch.bfloat16).eval()
    e.device=torch.device('cpu')
    e.image_id=cfg.image_token_id
    e.eos=[cfg.eos_token_id] if isinstance(cfg.eos_token_id,int) else cfg.eos_token_id
    e.decode=lambda prefilled,limit:prefilled[0].argmax(dim=-1,keepdim=True)
    print('tiny loaded',flush=True)


    from photo_match_run import lengths,inputs,measure
    from photo_match_design import panels,prompts
    p,h=panels()
    print("LENGTHS",json.dumps(lengths(e,p),sort_keys=True),flush=True)
    key,z=p["dev"][0]
    blobs=inputs(p["dev"],"photo")
    events=[]
    def log(*args,**kwargs):events.append(args[0])
    run=measure(e,[blobs[r["uid"]] for r in z],prompts(z),False,True,True,log,limit=2)
    for v in run["displays"]:
        a,b=v["passes"]
        assert not a["swapped"] and b["swapped"] and a["rows"]==b["rows"]
        assert len(a["rows"])==5 and len(a["replays"])==5 and not b["replays"]
        assert a["stress"]["check"]["steps"]==2 and a["details"]["cut"]==306
    print("PAIRED",dict(displays=2,starts=2,inputs=10,rows=180,exchanged=180,events=len(events)),flush=True)
    print("OK",flush=True)


if __name__=="__main__":main()
