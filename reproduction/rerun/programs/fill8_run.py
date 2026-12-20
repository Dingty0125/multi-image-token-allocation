"""The same eight readings on the two original panels at 288 sites."""
import argparse
import factor_journal as journal
import json
import time
from pathlib import Path
import os

import numpy
import torch
import transformers
from vtc import data, engine, diversity
from vtc.engine import Engine
from vtc.data import MODELS, root_for
from chart_vision import vision
from cord_pack import bits, template_ids
from probe import save_json, fingerprint
from operand_diagnostic import reduced
from factor_design import ROWS, LIMIT, digest
from factor_run import (NAMES as PRIOR, AUX, inputs, timestamp, memory, detect, read_grid)
from fill8_design import panels, prompts, orders

NAMES=PRIOR+("fill8_design","fill8_run")
JOBS={"dev":"fpsm7","fill":"fppair7"}


def lengths(e,all_pairs):
    lengths={}
    def suffix(p):
        raw,_,start,_=template_ids(e,p,2)
        return len(raw)-start
    for name,groups in all_pairs.items():
        sizes=[suffix(text) for _,rows in groups for text in prompts(rows)]
        lengths[name]=[len(sizes),min(sizes),max(sizes),digest(sizes)]
    n=suffix(AUX)
    assert max(sz[2] for sz in lengths.values())<=n<=112
    return dict(real=lengths,auxiliary=n)


def measure(e,photos,questions,primary,exchange,development,log,limit=LIMIT):
    assert len(photos)==2 and all(im.size==(672,448) for im in photos)
    assert len(questions) in (2,4) and limit in (2,LIMIT) and (development or limit==LIMIT)
    assert exchange and (not development or not primary)
    start=timestamp(e)
    enc=[]
    for side,img in enumerate(photos):
        journal.remember("start-image",side=side)
        record=vision(e,img,development)
        enc.append(record)
        journal.remember("completed-image",side=side,checks=record[2],weights=record[1].tolist(),visual=bits(record[0]))
    vv=[v[0] for v in enc]
    weights=[r[1].tolist() for r in enc]
    resources=dict(vision=[r[2] for r in enc],weights=weights,visual=[bits(x) for x in vv])
    log("encoded",source=digest(resources))
    encoded=timestamp(e)-start
    journal.remember("vision",data=resources)
    displays=[]
    for flip in (0,1):
        log("display",flip=flip)
        journal.remember("display",flip=flip)
        begin=timestamp(e)
        step=1-2*flip
        values=torch.cat(vv[::step])
        priority=weights[::step]
        signal=detect(e,values,priority,questions)
        preview=timestamp(e)-begin
        log("preview",signature=digest(signal))
        journal.remember("preview",signal=signal)
        output=[]
        for swap in (primary,not primary):
            journal.remember("pass",swapped=swap)
            item=read_grid(e,values,photos[::step],priority,questions+([AUX] if development else []),
                           swap,development,log,limit)
            output.append(item)
            journal.remember("completed-pass",values=item)
        journal.exchange(output,development)
        displays.append(dict(flip=flip,signal=signal,preview=preview,passes=output))
        log("checked",signature=digest(displays[-1]))
    return dict(displays=displays,images=resources,encoded=encoded)

def signature(groups,proof,panel,exchange):
    root=Path("pheval7/spec.json")
    prior=json.loads(root.read_bytes())
    assert prior["model"]=="7b" and prior["source"]=="photo" and prior["index"]==proof["inputs"]
    versions=dict(torch=torch.__version__,cuda=torch.version.cuda,numpy=numpy.__version__,
                  transformers=transformers.__version__,gpu=torch.cuda.get_device_name())
    assert prior["versions"]==versions and prior["revisions"]==data.REVISIONS
    external={Path(m.__file__).name:Path(m.__file__) for m in (engine,data,diversity)}
    current={n:fingerprint(external.get(n,n)) for n in prior["sources"]}
    assert current==prior["sources"]
    current.update({n+".py":fingerprint(n+".py") for n in NAMES})
    rows=groups[panel]
    requests=2*sum(len(prompts(pair)) for _,pair in rows)
    return dict(model="7b",dataset="photo",treatment="complete-eight",panel=panel,exchange=exchange,
                split="dev" if panel=="dev" else "eval",smoke=panel=="dev",blocks=len(rows),
                settings=ROWS,origin=fingerprint(root),inputs=proof,orders=digest(orders(rows,panel)),
                versions=versions,revisions=data.REVISIONS,sources=current,
                cap=LIMIT,sites=384,width=288,backend="math",reader_reduced=False,initial=True,tf32=False,
                requests=requests)


def block(e,group,blobs,primary,exchange,development,path):
    start=timestamp(e)
    key,rows=group
    log=path.with_suffix(".log")
    with log.open("x") as f,journal.capture(path):
        def event(phase,**fields):
            f.write(json.dumps(dict(phase=phase,**fields),separators=(",",":"),allow_nan=False)+"\n")
            f.flush()
        try:
            journal.remember("block",development=development,primary=primary,exchange=exchange)
            txt=prompts(rows)
            images=[blobs[r["uid"]] for r in rows["images"]]
            event("start",primary=primary,exchange=exchange,questions=digest(txt))
            data=measure(e,images,txt,primary,exchange,development,event)
            event("end",guard=reduced())
        except Exception as exc:
            event("failure",error=type(exc).__name__)
            raise
    save_json(path,dict(key=key,log=fingerprint(log),**data))
    return dict(requests=2*len(txt),seconds=timestamp(e)-start,sha=fingerprint(path),**memory(e))


@torch.inference_mode()
def main():
    t=time.perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--panel",choices=tuple(JOBS),required=True)
    p.add_argument("--exchange",choices=("all",),required=True)
    a=p.parse_args()
    if not __debug__:raise RuntimeError("enable assertions")
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv("HF_HUB_OFFLINE")=="1" and reduced() and not torch.backends.cuda.matmul.allow_tf32
    dev=a.panel=="dev"
    assert a.exchange=="all"
    assert a.out.name==JOBS[a.panel]
    a.out.mkdir(exist_ok=False)
    groups,proof=panels()
    spec=signature(groups,proof,a.panel,a.exchange)
    pairs=groups[a.panel]
    rule=orders(pairs,a.panel)
    blobs=inputs(pairs,"photo")
    e=Engine(root_for(a.cache,MODELS["7b"]))
    assert e.net.get_input_embeddings().weight.dtype==torch.bfloat16
    assert e.net.config.text_config._attn_implementation=="sdpa"
    spec.update(eos=sorted(e.eos),suffix=lengths(e,groups))
    save_json(a.out/"spec.json",spec)
    setup=timestamp(e)-t
    print(json.dumps(dict(setup=setup,manifest=fingerprint(a.out/"spec.json"))),flush=True)
    start=timestamp(e)
    count=0
    for i,(group,(swap,selected)) in enumerate(zip(pairs,rule,strict=True)):
        meta=block(e,group,blobs,swap,selected,dev,a.out/f"{i:04d}.json")
        count+=meta["requests"]
        elapsed=timestamp(e)-start
        print(json.dumps(dict(block=i+1,blocks=len(pairs),processed=count,elapsed=elapsed,
            remaining=round(elapsed/count*(spec["requests"]-count)),**meta),allow_nan=False),flush=True)
    assert count==spec["requests"] and reduced()
    print("COMPLETE",flush=True)


if __name__=="__main__":main()
