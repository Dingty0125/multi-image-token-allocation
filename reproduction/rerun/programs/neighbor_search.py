"""Outcome-informed search on a single designated gallery. Runs only on cached inputs."""
from time import perf_counter
import json
import torch

from neighbor_design import (BATCH,DELTAS,SEED,PIVOTS,KSET,contexts,decision,construct,hybrids,
                             sorted_ids,candidates,policy)
from neighbor_inputs import read,settings,data,build,save_once
from neighbor_reader import split
from probe import fingerprint


def measure(b,opts,k,f,smoke):
    answers=[]
    checks=[]
    for start in range(0,PIVOTS,BATCH):
        masks=[sorted_ids(v,f) for v in opts[start:start+BATCH]]
        recipe=[z for i in range(len(masks)) for z in policy(k,f,i)]
        x=split(b,masks,recipe,smoke=smoke)
        assert len(x['answers'])==2*len(masks)
        answers+=x['answers']
        checks.append(x['check'])
    return dict(answers=answers,checks=checks)


@torch.inference_mode()
def main():
    a=settings()
    cfg,items,ranks=data(a,['neighbor_search'])
    cases=contexts(a.smoke)
    cfg.update(seed=SEED,deltas=DELTAS,pivots=PIVOTS,batch=BATCH,contexts=cases,
               stage='discovery',interventions=KSET)
    save_once(a.out/'spec.json',cfg)
    tasks,evidence=build(a,cfg,items)
    frames=[]
    start=perf_counter()
    for i,(style,side,unit) in enumerate(cases):
        path=a.out/f'{i:04d}.json'
        if not path.exists():
            tic=perf_counter()
            result={}
            for k in KSET:
                opts=candidates(ranks,style,side,k,unit)
                result[str(k)]=[measure(b,opts,k,f,a.smoke) for f,b in enumerate(tasks)]
            save_once(path,dict(context=[style,side,unit],evidence=evidence,measurements=result,seconds=perf_counter()-tic))
        payload=read(path)
        assert payload['context']==[style,side,unit] and payload['evidence']==evidence
        frames.append(payload)
        elapsed=perf_counter()-start
        print(json.dumps(dict(block=i+1,total=len(cases),seconds=round(elapsed,3),
              remaining=round(elapsed/(i+1)*(len(cases)-i-1)),
              peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    result=decision(frames) if not a.smoke else dict(choice=None)
    win=result['choice']
    if win:
        result['permutations']=construct(ranks,win['style'],win['side'],win['cuts'])
        result['hybrids']=hybrids(result['permutations'],win['side'])
    result['digests']=[fingerprint(a.out/f'{j:04d}.json') for j in range(len(cases))]
    save_once(a.out/'discovery.json',result)
    print(json.dumps(dict(found=bool(win),sha=fingerprint(a.out/'discovery.json'))),flush=True)
    print('COMPLETE',flush=True)

if __name__=='__main__':
    main()
