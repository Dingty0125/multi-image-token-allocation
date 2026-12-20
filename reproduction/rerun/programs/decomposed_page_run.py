"""Suffix masking and boosting on original two-page inputs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import torch
import transformers
from alt_smol import Gallery,Alt
from cord_pack import bits
from mp_design import cue,H,W
from mp_run import resize,timestamp
from mp_vision import vision
from native_pairs_design import selection,subset
from native_pairs2 import DB,load_docs,read,save_json,fingerprint,Engine,root_for,MODELS,data,engine,diversity
from one_gallery import One
from operand_diagnostic import reduced
from decomposed_page_design import GRID,LIMIT,ROWS,layout,questions,digest
from decomposed_page_grid import Paired,protected
from decomposed_page_replay import verify
from smol_engine import Smol
from smol_inputs import REPO,REV

NAMES=("decomposed_page_run","decomposed_page_design","decomposed_page_grid","decomposed_page_replay",
       "balanced_design","neighbor_reader","operand_diagnostic")
AUX="What is the heading of the second page?"+(" Read the printed words."*9)


def prompt_info(b):
    return dict(words=len(b.user),user_sha=sha256(str(b.user).encode("ascii")).hexdigest(),pack=b.checks,
                suffix=b.ids.shape[-1]-b.l)


def memory(e):
    if e.device.type=="cpu":return {}
    free,total=torch.cuda.mem_get_info()
    p=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
           total=total,free=free)
    assert 0<p["allocated"]<=p["reserved"] and 10*p["reserved"]<9*total and free*10>=total,p
    return p


def measure(e,blobs,texts,smol,dev,signal,limit=LIMIT):
    # Neither an index object nor a previous prediction enters this function.
    t=timestamp(e.device)
    refs,first,keys=questions(texts)
    assert limit in (2,LIMIT) and (dev or limit==LIMIT)
    assert len(blobs)==2 and bool(first)
    prompts=[cue(texts[i]) for i in first]
    if dev:
        assert len(prompts)==1 and prompts[0]!=cue(AUX)
        prompts.append(cue(AUX))
    imgs=list(map(resize,blobs))
    assert all(v.size==(672,896) for v in imgs)
    if smol:
        g=Gallery(e,imgs,prompts[0],dev)
        weights=None
        info=dict(vision=g.summary)
        make=lambda p:Alt(g,p,dev)
    else:
        enc=[vision(e,z,dev) for z in imgs]
        weights=[r[1].tolist() for r in enc]
        values=torch.cat([r[0] for r in enc])
        info=dict(vision=[r[2] for r in enc],weights=weights,visual=[bits(r[0]) for r in enc])
        make=lambda p:One(e,values,H,W,p,imgs,dev)
    grid=layout(weights)
    initial=make(prompts[0])
    assert len(initial.vi)==(810 if smol else 1536)
    signal("encoded",layout=digest(grid),images=digest(info))
    calls=[0];results=[];proofs=[];stress=None;stress_time=0.
    with protected(e,calls):
        bank=Paired(initial,grid,smol,audit=dev)
        prepared=timestamp(e.device)-t
        signal("prefix",details=bank.details)
        for j,prompt in enumerate(prompts):
            b=initial if j==0 else make(prompt)
            u=prompt_info(b)
            if dev and j==1:assert 48<=u["suffix"]<=100
            else:assert u["suffix"]<=48
            signal("prompt",j=j,user=u["user_sha"])
            row,scores=bank.read(b,limit)
            results.append(dict(**u,**row))
            signal("completed",j=j,result=digest(results[-1]))
            if dev:
                proof=verify(b,bank,grid,weights,row,scores,limit)
                signal("verified",j=j,evidence=digest(proof))
                proofs.append(proof)
                if j==1:
                    bank.audit=False
                    before=timestamp(e.device)
                    stress_b=make(prompt)
                    extra,_=bank.read(stress_b,limit,stress=True)
                    stress_time=timestamp(e.device)-before
                    assert extra["check"]["steps"]==limit
                    stress=dict(**prompt_info(stress_b),**extra)
            del scores
    assert reduced() and calls[0]>=bank.calls==1+sum(z["check"]["steps"] for z in results)+int(dev)*limit
    return dict(refs=refs,first=first,keys=keys,metadata=info,plan=digest(grid),bank=bank.details,
                prompts=results,replays=proofs,calls=calls[0],main_calls=bank.calls,
                stress=stress,stress_time=stress_time,prepared=prepared,resources=memory(e))


def check_origin(a,cohort,idx):
    previous=Path(a.source)/"spec.json"
    prior=read(previous)
    smoke=a.smoke
    model=prior["model"]
    smol=model=="smol2"
    assert model in ("7b","smol2") and prior["smoke"]==smoke
    assert a.source=="mpp"+("sm" if smoke else "eval")+("s" if smol else "7")
    assert not smol and a.out.name=="d"+GRID+a.source[3:] and a.offset==0 and a.limit==int(smoke)
    assert prior["blocks"]==len(cohort)==(1 if smoke else 173)
    assert sum(len(b["galleries"]) for b in cohort)==prior["galleries"]==(1 if smoke else 184)
    assert len(subset(cohort))==prior["questions"]==(1 if smoke else 834)
    assert prior["index"]==fingerprint(idx) and prior["max_answer"]==LIMIT
    assert prior["versions"]==dict(torch=torch.__version__,cuda=torch.version.cuda,
        transformers=transformers.__version__,gpu=torch.cuda.get_device_name())
    assert prior["mirror"]==fingerprint(Path(os.environ["ARIS_WORK"])/"ops/mirror.py")
    revisions=dict(data.REVISIONS)
    if smol:
        revisions[REPO]=REV
        assert prior["manifest"]==fingerprint("SmolVLM2.json")
    assert revisions==prior["revisions"]
    external={Path(m.__file__).name:Path(m.__file__) for m in (engine,data,diversity)}
    current={n:fingerprint(external.get(n,n)) for n in prior["sources"]}
    assert current==prior["sources"]
    current.update({n+".py":fingerprint(n+".py") for n in NAMES})
    out={k:prior[k] for k in ("model","dataset","split","offset","limit","blocks","questions",
                               "smoke","galleries","index","versions","revisions","mirror")}
    out.update(source=a.source,origin=fingerprint(previous),sources=current,backend="math",
               treatment="decomposed-page-"+GRID,initial=True,reader_reduced=False,tf32=False,cap=LIMIT,
               settings=ROWS,distinct=1 if smoke else 831,per_page=405 if smol else 768)
    return smol,out

def block(e,task,smol,dev,blobs,bodies,path):
    begin=timestamp(e.device)
    log=path.with_suffix(".log")
    studied=[]
    with log.open("x") as f:
        def event(phase,**fields):
            f.write(json.dumps(dict(phase=phase,**fields),separators=(",",":"),allow_nan=False)+"\n")
            f.flush()
        try:
            event("start",size=len(task["galleries"]))
            for g in task["galleries"]:
                entries=[r["qid"] for r in g["items"]]
                images=[blobs[k] for k in g["pages"]]
                texts=[bodies[k] for k in entries]
                event("display",seq=len(studied))
                result=measure(e,images,texts,smol,dev,event)
                assert result["keys"]==[z["qsha"] for z in g["items"]]
                event("done",signature=digest(result))
                studied.append(dict(pages=g["pages"],entries=entries,**result))
            event("end",guard=reduced())
        except Exception as exc:
            event("failure",error=type(exc).__name__)
            raise
    item=dict(key=task["key"],galleries=studied,log=fingerprint(log))
    save_json(path,item)
    return dict(inputs=sum(len(z["first"]) for z in studied),seconds=timestamp(e.device)-begin,
                displays=len(studied),sha=fingerprint(path),**memory(e))


@torch.inference_mode()
def main():
    t=time.perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source",choices=("mppsms","mppsm7","mppevals","mppeval7"),required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--offset",type=int,choices=(0,),default=0)
    p.add_argument("--limit",type=int,choices=(0,1),default=0)
    a=p.parse_args()
    if not __debug__:raise RuntimeError("enable assertions")
    os.umask(0o077);torch.set_num_threads(2)
    assert os.getenv("HF_HUB_OFFLINE")=="1" and reduced() and not torch.backends.cuda.matmul.allow_tf32
    a.out.mkdir(exist_ok=False)
    idx=Path("mp_data/index.json")
    raw=read(idx)
    assert raw["dataset"]==DB and all(fingerprint(k)==v for k,v in raw["sources"].items())
    cohort=selection(raw["rows"],a.smoke,0,a.limit)
    smol,spec=check_origin(a,cohort,idx)
    blobs,bodies=load_docs(cohort)
    e=Smol() if smol else Engine(root_for(a.cache,MODELS["7b"]))
    if smol:e.image_id=e.net.config.image_token_id
    assert e.net.get_input_embeddings().weight.dtype==torch.bfloat16
    assert e.net.config.text_config._attn_implementation=="sdpa"
    spec.update(eos=sorted(e.eos))
    save_json(a.out/"spec.json",spec)
    setup=timestamp(e.device)-t
    print(json.dumps(dict(setup=setup,manifest=fingerprint(a.out/"spec.json"))),flush=True)
    start=timestamp(e.device);count=0
    for i,task in enumerate(cohort):
        meta=block(e,task,smol,a.smoke,blobs,bodies,a.out/f"{i:04d}.json")
        count+=meta["inputs"]
        elapsed=timestamp(e.device)-start
        print(json.dumps(dict(block=i+1,blocks=len(cohort),processed=count,elapsed=elapsed,
            remaining=round(elapsed/count*(spec["distinct"]-count)),**meta),allow_nan=False),flush=True)
    assert count==spec["distinct"] and reduced()
    print("COMPLETE",flush=True)


if __name__=="__main__":main()
