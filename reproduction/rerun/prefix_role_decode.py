"""CPU confirmation of prompts, active token IDs and decoded answers from the saved runs."""
from pathlib import Path
from hashlib import sha256
import json,os,sys


def confirm(root,key):
    rows={"qrsm7":("dev",1),"qrseen7":("familiar",136),"qrnew7":("single",157)}
    panel,blocks=rows[key]
    dev=panel=="dev"
    from photo_match_design import panels,prompts
    assert os.environ["HF_HUB_OFFLINE"]=="1" and os.environ["CUDA_VISIBLE_DEVICES"]==""
    from transformers import AutoProcessor,GenerationConfig
    import torch
    assert not torch.cuda.is_available()
    here=root/key
    folder=root/"cache/snapshots/Qwen/Qwen2.5-VL-7B-Instruct/cc594898137f460bfe9f0759e9844b3ce807cfb5"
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
    for rel in ("photo_data/index.json","photo_audit/index.json","photo_match_design.py","polar_design3.py"):
        read(root/rel)
    spec=json.loads(read(here/"spec.json"))
    groups,inputs=panels(root)
    assert spec["inputs"]==inputs and spec["model"]=="7b" and spec["panel"]==panel
    assert spec["blocks"]==len(groups[panel])==blocks
    proc=AutoProcessor.from_pretrained(folder,use_fast=False,local_files_only=True,trust_remote_code=False)
    tok=proc.tokenizer
    stops=GenerationConfig.from_pretrained(folder,local_files_only=True).eos_token_id
    stops=set([stops] if type(stops) is int else stops)
    assert sorted(stops)==spec["eos"] and tok.eos_token_id in stops
    checked=units=caps=last=questions=0
    for i,(uid,images) in enumerate(groups[panel]):
        data=json.loads(read(here/f"{i:04d}.json"))
        assert data["key"]==uid
        texts=prompts(images)
        if dev:texts.append("Use the photo with a bicycle. What is the color of the bicycle?"+(" Answer in one word."*11))
        for g in data["displays"]:
            for batch in g["passes"]:
                for p,s in zip(batch["rows"],texts,strict=True):
                    seq=tok(s,add_special_tokens=False).input_ids
                    assert seq==p["user"]
                    full=proc.apply_chat_template([{"role":"user","content":[{"type":"image"},{"type":"image"},
                                    {"type":"text","text":s}]}],tokenize=False,add_generation_prompt=True)
                    raw=tok(full,add_special_tokens=False).input_ids
                    assert raw[20:20+len(seq)]==seq and len(raw)+766==p["pack"]["full_len"]
                    assert tok.convert_ids_to_tokens([raw[k] for k in (16,17,19)])==[
                        "<|vision_end|>","<|vision_start|>","<|vision_end|>"]
                    assert [raw[k] for k in (16,17,19)]==batch["details"]["markers"]
                    questions+=1
                    assert len(p["answers"])==22
                    for v in p["answers"]:
                        ids=v["tokens"]
                        assert 0<len(ids)<=24 and len(ids)==v["generated"]==len(v["gaps"])
                        assert all(type(n) is int and 0<=n<len(tok) for n in ids)
                        k=next((j for j,n in enumerate(ids) if n in stops),len(ids))
                        cap=(k==len(ids))
                        assert v["capped"] is cap and (len(ids)==24 if cap else k==len(ids)-1)
                        assert tok.decode(ids[:k],skip_special_tokens=True).strip()==v["pred"]
                        checked+=1
                        units+=len(ids)
                        caps+=cap
                        last+=(not cap and len(ids)==24)
    assert checked==22*questions
    return dict(name=key,checked=checked,prompts=questions,decisions=units,caps=caps,eos_at_24=last,files=record)


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==2
    print(json.dumps(confirm(Path("."),sys.argv[1]),sort_keys=True))
