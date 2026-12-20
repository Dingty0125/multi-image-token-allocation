"""CPU confirmation of prompts, active token IDs and decoded answers from the saved runs."""
from pathlib import Path
from hashlib import sha256
import json,os,sys


def forced(batch,tokenizer):
    """Decode with stopping disabled, preserving tokens after the ordinary stop."""
    entries=batch["stress"]["answers"]
    assert len(entries)==18
    for answer in entries:
        ids=answer["tokens"]
        assert len(ids)==len(answer["gaps"])==answer["generated"]==24 and answer["capped"] is True
        assert all(type(n) is int and 0<=n<len(tokenizer) for n in ids)
        assert all(type(g) in (int,float) and 0<=g<float("inf") for g in answer["gaps"])
        assert tokenizer.decode(ids,skip_special_tokens=True).strip()==answer["pred"]
    return len(entries)


def confirm(root,key):
    rows={"htsm7":("dev",1),"hteval7":("hint",174)}
    panel,blocks=rows[key]
    dev=panel=="dev"
    from hint_design import panels,prompts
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
    for rel in ("hint-requests.json","hint_design.py","photo_match_design.py","polar_design3.py"):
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
    profile=spec["suffix"]["field"]
    tags=[tok(" "+s,add_special_tokens=False).input_ids for s in ("unknown","first","second")]
    assert tags==[[v] for v in profile["ids"]]
    assert spec["suffix"]["checked"]==350
    checked=units=caps=last=questions=stress=0
    for i,(uid,images) in enumerate(groups[panel]):
        data=json.loads(read(here/f"{i:04d}.json"))
        assert data["key"]==uid
        texts=prompts(images)
        if dev:texts.append("Use the photo with a bicycle. What is the color of the bicycle?"+(" Answer in one word."*11))
        for g in data["displays"]:
            for batch in g["passes"]:
                if dev:stress+=forced(batch,tok)
                else:assert batch['stress'] is None
                streams=[]
                for p,s in zip(batch["rows"],texts,strict=True):
                    seq=tok(s,add_special_tokens=False).input_ids
                    assert seq==p["user"]
                    full=proc.apply_chat_template([{"role":"user","content":[{"type":"image"},{"type":"image"},
                                    {"type":"text","text":s}]}],tokenize=False,add_generation_prompt=True)
                    raw=tok(full,add_special_tokens=False).input_ids
                    assert raw[20:20+len(seq)]==seq and len(raw)+766==p["pack"]["full_len"]
                    streams.append(raw)
                    questions+=1
                    assert len(p["answers"])==18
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
                for start in (0,4):
                    original=streams[start]
                    three=streams[start+1:start+4]
                    diff=[k for k,x in enumerate(zip(*three,strict=True)) if len(set(x))>1]
                    assert diff==[20+profile["user"]]
                    assert [z[diff[0]] for z in three]==profile["ids"]
                    assert all(z[:20]+z[20+profile["added"]:]==original for z in three)
    assert checked==18*questions and stress==(72 if dev else 0)
    return dict(name=key,checked=checked,prompts=questions,decisions=units,caps=caps,eos_at_24=last,files=record,
                forced=stress,forced_steps=24*stress)


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==2
    print(json.dumps(confirm(Path("."),sys.argv[1]),sort_keys=True))
