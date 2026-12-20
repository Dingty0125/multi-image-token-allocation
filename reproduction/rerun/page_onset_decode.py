"""Decode every non-stress token trace independently from the offline model resources.

Run on CPU using the local snapshots in the selected work directory. No raw output, text,
scores or device identifiers are written. The linked inputs accompany each check.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,os


def confirm(root,key):
    assert key in {"posms","posm7","poeval7","poevals"}
    assert os.environ.get("HF_HUB_OFFLINE")=="1" and os.environ["CUDA_VISIBLE_DEVICES"]==""
    from transformers import AutoProcessor,GenerationConfig
    import torch
    assert not torch.cuda.is_available()
    dev=key.startswith("posm")
    smol=key.endswith("s")
    here=root/key
    folder=(root/"assets/HuggingFaceTB/SmolVLM2-2.2B-Instruct/be92141c8d0ceb98596a923c308ac2bbb4a7c466"
            if smol else root/"cache/snapshots/Qwen/Qwen2.5-VL-7B-Instruct/cc594898137f460bfe9f0759e9844b3ce807cfb5")
    record={}
    def read(path):
        data=path.read_bytes()
        name=str(path.relative_to(root))
        assert name not in record
        record[name]=sha256(data).hexdigest()
        return data
    for ext in ("*.json","*.txt"):
        for path in sorted(folder.glob(ext)):
            if "safetensors" not in path.name:read(path)
    spec=json.loads(read(here/"spec.json"))
    assert spec["smoke"] is dev and spec["model"]==("smol2" if smol else "7b")
    assert spec["blocks"]==(1 if dev else 173)
    tok=AutoProcessor.from_pretrained(folder,use_fast=False,local_files_only=True,trust_remote_code=False).tokenizer
    cfg=GenerationConfig.from_pretrained(folder,local_files_only=True)
    stops=cfg.eos_token_id
    stops=set([stops] if type(stops) is int else stops)
    assert sorted(stops)==spec["eos"] and tok.eos_token_id in stops
    checked=units=caps=last=0
    for i in range(spec["blocks"]):
        for g in json.loads(read(here/f"{i:04d}.json"))["galleries"]:
            assert (g["stress"] is not None)==dev
            for prompt in g["prompts"]:
                assert len(prompt["answers"])==18
                for v in prompt["answers"]:
                    ids=v["tokens"]
                    assert 0<len(ids)<=32 and len(ids)==v["generated"]==len(v["gaps"])
                    assert all(isinstance(n,int) and 0<=n<len(tok) for n in ids)
                    k=next((j for j,n in enumerate(ids) if n in stops),len(ids))
                    cap=(k==len(ids))
                    assert v["capped"] is cap and (len(ids)==32 if cap else k==len(ids)-1)
                    assert tok.decode(ids[:k],skip_special_tokens=True).strip()==v["pred"]
                    checked+=1
                    units+=len(ids)
                    caps+=cap
                    last+=(not cap and len(ids)==32)
    assert checked==(36 if dev else 14958)
    return dict(name=key,checked=checked,decisions=units,caps=caps,eos_at_32=last,files=record)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names",nargs="+",choices=["posms","posm7","poevals","poeval7"])
    parser.add_argument("--work",type=Path,default=Path("work"))
    args=parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    from .inputs import check_modules,check_inputs
    check_modules()
    for name in args.names:
        check_inputs(args.work,["smol2" if name.endswith("s") else "7b"])
        result=confirm(args.work,name)
        print(json.dumps(result,sort_keys=True))
