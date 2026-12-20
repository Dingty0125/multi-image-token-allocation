"""Regenerate the original photo prompts. Keep the scoring file off the worker."""
from photo_match_design import panels, prompts, orders, target, clean, code
from hashlib import sha256
import json
from pathlib import Path


def build(base="."):
    blocks, proof = panels(base)
    outside = {"dev":[], "fill":[]}
    inside = {"dev":[], "fill":[]}
    for panel in ("dev", "familiar", "single"):
        dest = "dev" if panel=="dev" else "fill"
        for i, ((key,pair),(swap,_)) in enumerate(zip(blocks[panel],orders(blocks[panel],panel),strict=True)):
            qs = prompts(pair)
            assert len(qs)==(2 if panel=="single" else 4)
            opaque = code("complete-eight",panel,key)
            images = [{a:r[a] for a in ("uid","file","digest")} for r in pair]
            outside[dest].append([opaque,dict(images=images,prompts=qs,swap=swap)])
            refs = [{a:r[a] for a in ("uid","qid","q","label","answers","query") if a in r} for r in pair]
            v = [sum(clean(s)==clean(r["label"]) for s in r["answers"]) for r in refs]
            assert min(v)>=5 and clean(refs[0]["label"])!=clean(refs[1]["label"])
            slots = [[target(pair,j,b) for j in range(len(qs))] for b in (0,1)]
            own = [s for s,r in enumerate(refs) if "query" in r]
            assert slots==[[s^b^neg for s in own for neg in (0,1)] for b in (0,1)]
            inside[dest].append(dict(key=opaque,ref=refs,slots=slots,votes=v,panel=panel,index=i))
    return dict(inputs=proof["inputs"],groups=outside), dict(identity=proof,groups=inside)


def encode(obj):
    return (json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()


def save(file, obj):
    data = encode(obj)
    if not file.exists():
        with file.open("xb") as f:f.write(data)
    assert file.read_bytes()==data
    print(file.name,len(data),sha256(data).hexdigest())


if __name__=="__main__":
    import sys
    assert __debug__ and len(sys.argv)==2
    root = Path(sys.argv[1])
    a,b = build(root)
    save(root/"fill-requests.json",a)
    save(root/"fill-references.json",b)
