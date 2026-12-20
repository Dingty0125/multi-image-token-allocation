"""Construct the single-cue shared-word input manifest separately from the grading records.

The worker receives only source image locators, rendered prompts, opaque keys and
the block order. Reference labels and target slots are kept for scoring after
the complete run. Requires licensed copies of the public benchmark indices.
"""
from pathlib import Path
import json
from hashlib import sha256
from photo_match_design import panels,prompts,digest,target,code,clean
from preview_inventory import inventory

LOCK="96d59e1a561fc468c66a3685cd721dc6ef5eafd4d91c7eed7d206b16b25f93ff"


def build(base="."):
    new,meta=inventory(base)
    assert meta==dict(previous=1070,base_questions=533,candidates=344,pairs=174,one=174,requests=696,
                      disjoint=174,images=348,cues=51,at_least_six=152,earlier_verbatim=97,digest=LOCK)
    assert digest(new)==LOCK
    old,proof=panels(base)
    info=json.loads((Path(base)/"photo_data/index.json").read_bytes())
    official={tuple(sorted(p)) for p in info["paired"]}
    order=sorted(range(len(new)),key=lambda i:code("hint-half-order",new[i][0]))
    assert len(set(code("hint-half-order",a) for a,_ in new))==len(order)
    flip={i:bool(rank%2) for rank,i in enumerate(order)}
    outside={"dev":[],"hint":[]}
    inside={"dev":[],"hint":[]}
    for panel,groups in (("dev",old["dev"]),("hint",new)):
        for index,(k,pair) in enumerate(groups):
            assert len(pair)==2
            if panel=="hint":
                assert pair[0]["q"]==pair[1]["q"] and pair[0]["uid"]!=pair[1]["uid"]
                assert tuple(sorted(a["qid"] for a in pair)) not in official
                bags=[{clean(t) for t in a["answers"]}-{""} for a in pair]
                assert bags[0].isdisjoint(bags[1])
            sides=[i for i,a in enumerate(pair) if "query" in a]
            assert len(sides)==(2 if panel=="dev" else 1)
            side=sides[0]
            text=prompts(pair)[:2]
            key=code("hint-handle",k)
            images=[{a:r[a] for a in ("file","uid","digest")} for r in pair]
            outside[panel].append([key,dict(images=images,prompts=text,swap=flip[index] if panel=="hint" else False)])
            ref=[{a:r[a] for a in ("label","answers","qid","query","uid","q") if a in r} for r in pair]
            votes=[sum(clean(z)==clean(r["label"]) for z in r["answers"]) for r in pair]
            if panel=="hint":
                assert min(votes)>=5 and all(clean(a["label"]) and len(a["answers"])==10 for a in pair)
            slots=[[target(pair,j,b) for j in (0,1)] for b in (0,1)]
            for b in (0,1):assert slots[b]==[side^n^b for n in (0,1)]
            inside[panel].append(dict(key=key,positions=[2*side,2*side+1],slots=slots,ref=ref,votes=votes))
    assert len({key for panel in outside.values() for key,_ in panel})==175
    return dict(inputs=proof["inputs"],groups=outside),dict(index=LOCK,selected=meta,groups=inside)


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
