"""Construct the text-matched input manifest separately from the grading records.

The worker receives only source image locators, rendered prompts, opaque keys and
the block order. Reference labels and target slots are kept for scoring after
the complete run. Requires licensed copies of the public benchmark indices.
"""
from pathlib import Path
import json
from hashlib import sha256
from photo_match_design import panels,prompts,digest,target,code,clean
from text_match_pairs import inputs,select

LOCK="4d51d6bbec9bc11ca781f9697a4182558b0940caaaf45c379ef95e7619151e41"


def build(base="."):
    events,counts=inputs(base)
    new,meta=select(events)
    assert meta==dict(candidates=1317,pairs=226,two=226,requests=1808,disjoint=226)
    assert digest(new)==LOCK
    old,proof=panels(base)
    order=sorted(range(len(new)),key=lambda i:code("text-half-order",new[i][0]))
    assert len(set(code("text-half-order",a) for a,_ in new))==len(order)
    flip={i:bool(rank%2) for rank,i in enumerate(order)}
    outside={"dev":[],"text":[]}
    inside={"dev":[],"text":[]}
    for panel,groups in (("dev",old["dev"]),("text",new)):
        for index,(k,pair) in enumerate(groups):
            assert len(pair)==2
            qs=prompts(pair)
            # Both prompts for one object stay adjacent. Which object is first
            # depends only on its COCO category name, independently of image order.
            sides=sorted((0,1),key=lambda i:pair[i]["query"])
            assert len(set(t["query"] for t in pair))==2
            pos=[2*s+n for s in sides for n in (0,1)]
            text=[qs[j] for j in pos]
            key=code("factor-handle",k)
            images=[{a:r[a] for a in ("file","uid","digest")} for r in pair]
            outside[panel].append([key,dict(images=images,prompts=text,swap=flip[index] if panel=="text" else False)])
            ref=[{a:r[a] for a in ("label","answers","qid","query","uid","q")} for r in pair]
            votes=[sum(clean(z)==clean(r["label"]) for z in r["answers"]) for r in pair]
            slots=[[target(pair,j,b) for j in pos] for b in (0,1)]
            for b in (0,1):
                assert slots[b]==[s^n^b for s in sides for n in (0,1)]
            inside[panel].append(dict(key=key,positions=pos,slots=slots,ref=ref,votes=votes))
    assert len({key for panel in outside.values() for key,_ in panel})==227
    return dict(inputs=proof["inputs"],groups=outside),dict(index=LOCK,counts=counts,selected=meta,groups=inside)


def encode(obj):
    return (json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()


def save(obj,file):
    payload=encode(obj)
    if not Path(file).exists():
        with open(file,"xb") as f:f.write(payload)
    assert Path(file).read_bytes()==payload
    print(Path(file).name,len(payload),sha256(payload).hexdigest())


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base",default=".")
    ap.add_argument("--inference",required=True)
    ap.add_argument("--grades",required=True)
    args=ap.parse_args()
    inference,grades=build(args.base)
    save(inference,args.inference)
    save(grades,args.grades)
