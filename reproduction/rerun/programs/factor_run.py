"""Run the full three-factor intervention for each direction with repeated anchors."""
import argparse
import factor_journal as journal
import json
import math
import time
from pathlib import Path
import os

import numpy
import torch
import transformers
from vtc import data,engine,diversity
from vtc.engine import Engine
from vtc.data import MODELS,root_for
from chart_vision import vision
from cord_pack import bits,template_ids
from one_gallery import One
from polar3 import inputs as read_images
from polar_design3 import parse,det_text
from probe import save_json,fingerprint
from query_page import binary
from operand_diagnostic import reduced
from factor_design import ROWS,LIMIT,digest,layout,preview_masks,panels,prompts,orders
from factor_grid import protected,Paired
from factor_replay import verify

NAMES=("factor_journal","factor_run","factor_grid","factor_design","factor_replay","photo_match_design",
       "retained_bank","neighbor_reader","operand_diagnostic","polar3","polar_run3")
AUX="Use the photo with a bicycle. What is the color of the bicycle?"+(" Answer in one word."*11)
JOBS={"dev":"fxsm7","text":"fxtext7"}


def inputs(blocks,source):
    assert source=="photo"
    return read_images([(k,r["images"]) for k,r in blocks],source)


def timestamp(e):
    if e.device.type=="cuda":torch.cuda.synchronize()
    return time.perf_counter()


def memory(e):
    if e.device.type=="cpu":return {}
    free,total=torch.cuda.mem_get_info()
    p=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
           total=total,free=free)
    assert 0<p["allocated"]<=p["reserved"] and 10*p["reserved"]<9*total and free*10>=total,p
    return p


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


def detect(e,values,weights,questions):
    assert reduced()
    subset=preview_masks(weights)
    signals=[]
    for i in range(0,len(questions),2):
        src,name,bit=parse(questions[i])
        assert (src,bit)==("photo",0) and parse(questions[i+1])==(src,name,1)
        journal.remember("start-cue",cue=i//2,term=digest(name),masks=subset)
        result=binary(e,values,subset,16,24,det_text(src,name))
        journal.remember("completed-cue",cue=i//2,term=digest(name),result=journal.snapshot(result))
        assert result["visual"]==96 and len(result["scores"])==2
        assert all(math.isfinite(y) for y in result["scores"])
        signals.append(dict(term=digest(name),**result))
    return signals


def supply(bank,b,limit,stress=False):
    # Restore canonical slot order independently of which half came first.
    log,logits=bank.read(b,limit,stress=stress)
    canonical=logits[bank.inv]
    if not torch.isfinite(canonical).all():journal.reject("nonfinite-first",batch=log,first=bits(canonical))
    for key in ("answers",):
        log[key]=[log[key][j] for j in bank.inv]
    log["check"]["active"]=[log["check"]["active"][j] for j in bank.inv]
    log["first"]=[bits(x) for x in canonical]
    journal.same("first-digests",log["anchors"],log["first"][0:9:4],batch=log)
    journal.same("repeat-digests",log["anchors"],log["first"][9:18:4],batch=log)
    return log,canonical


def read_grid(e,values,images,weights,texts,swapped,development,log,limit):
    start=timestamp(e)
    def build(text):
        return One(e,values,16,24,text,images,development)
    base=build(texts[0])
    grid=layout(weights)
    assert len(base.vi)==768
    paths=[];confirm=[];calls=[0];stress=None;full=0.
    with protected(e,calls):
        bank=Paired(base,grid,False,audit=development,swap=swapped)
        prepare=timestamp(e)-start
        log("prefix",swapped=swapped,signature=digest(bank.details))
        for j,text in enumerate(texts):
            b=base if j==0 else build(text)
            log("prompt",number=j)
            info=dict(user=b.user,pack=b.checks,suffix=b.ids.shape[1]-b.l)
            assert 0<info["suffix"]<=112
            journal.remember("start-row",number=j,swapped=swapped)
            row,scores=supply(bank,b,limit)
            journal.remember("complete-row",number=j,values=row,info=info,trail=bank.trail)
            if development and not swapped:
                # Replay() compares before the auxiliary first-logit digest is attached.
                plain={k:v for k,v in row.items() if k!="first"}
                confirm.append(verify(b,bank,grid,weights,plain,scores,limit))
                journal.remember("confirmed",number=j,verification=confirm[-1])
            if development:
                row["trail"]=bank.trail.copy()
            paths.append(dict(**row,**info))
            log("verified",number=j,signature=digest(paths[-1]))
            del scores
        if development:
            assert texts[-1]==AUX
            bank.audit=False
            journal.remember("forced",swapped=swapped)
            before=timestamp(e)
            long_b=build(AUX)
            stress,other=supply(bank,long_b,limit,stress=True)
            journal.same("forced-steps",stress["check"]["steps"],limit,values=stress)
            del other
            full=timestamp(e)-before
            journal.remember("forced-complete",values=stress)
    assert reduced() and calls[0]>=bank.calls==1+sum(x["check"]["steps"] for x in paths)+int(development)*limit
    return dict(swapped=swapped,details=bank.details,rows=paths,replays=confirm,stress=stress,plan=digest(grid),
                calls=calls[0],reader=bank.calls,prepare=prepare,full=full,elapsed=timestamp(e)-start,
                memory=memory(e))


def measure(e,photos,questions,primary,exchange,development,log,limit=LIMIT):
    assert len(photos)==2 and all(im.size==(672,448) for im in photos)
    assert len(questions)==4 and limit in (2,LIMIT) and (development or limit==LIMIT)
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
    return dict(model="7b",dataset="photo",treatment="text-factor",panel=panel,exchange=exchange,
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
