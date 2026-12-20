"""CPU structural checks on a random tiny network. Outputs are discarded, never study evidence."""
if not __debug__:raise RuntimeError("enable assertions")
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
    torch.manual_seed(261492)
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


    exercise(e,False)
"""Exercise a reduced, untrained SmolVLM model on CPU with real processor layouts."""
import os,torch
from transformers import AutoConfig,SmolVLMForConditionalGeneration
from smol_inputs import processor,ROOT
from smol_engine import Smol

@torch.inference_mode()
def tiny_smol():
    assert not torch.cuda.is_available() and os.getenv('HF_HUB_OFFLINE')=='1'
    torch.set_num_threads(2);torch.manual_seed(261492)
    e=Smol.__new__(Smol)
    e.proc=processor();e.tokenizer=e.proc.tokenizer
    cfg=AutoConfig.from_pretrained(ROOT,trust_remote_code=False,local_files_only=True)
    v=cfg.vision_config;t=cfg.text_config
    v.hidden_size=32;v.intermediate_size=64;v.num_attention_heads=4;v.num_hidden_layers=1
    t.hidden_size=128;t.num_attention_heads=2;t.num_key_value_heads=1;t.num_hidden_layers=2;t.intermediate_size=128
    t.head_dim=64
    if hasattr(cfg,'hidden_size'):cfg.hidden_size=128
    cfg._attn_implementation='sdpa';t._attn_implementation='sdpa'
    e.net=SmolVLMForConditionalGeneration(cfg).cpu().to(torch.bfloat16).eval()
    e.device=e.net.device;e.image_id=e.net.config.image_token_id;e.eos=[e.tokenizer.convert_tokens_to_ids('<end_of_utterance>')]

    exercise(e,True)

def exercise(e,smol):
    from quota_page_run import measure
    from native_pairs2 import load_docs
    from native_pairs_design import grouped,subset
    data=json.loads(Path("mp_data/index.json").read_bytes())["rows"]
    blocks=grouped(data,True)
    blobs,bodies=load_docs(blocks)
    r=subset(blocks)[0]
    imgs=[blobs[s] for s in r["pages"][:2]]
    observed=[]
    def log(what,**kw):observed.append(what)
    v=measure(e,imgs,[bodies[r["qid"]]],smol,True,log,2)
    assert observed.count("verified")==len(v["prompts"])==len(v["replays"])==2
    assert all(len(x["tokens"])==18 for x in v["replays"])
    assert v["bank"]["twins"]==14
    for row in v["prompts"]+[v["stress"]]:
        assert row["check"]["active"][10]==[0,384]
        assert row["check"]["active"][16]==[384,0]
        assert len(row["anchors"])==2
    print("TEST",{"smol":smol,"cut":v["bank"]["cut"],"validated":36,
                  "stress":v["stress"]["check"]["steps"],"guarded":v["calls"]},flush=True)


if __name__=="__main__":
    main()
    print("PASS",flush=True)
