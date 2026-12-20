"""Fresh deterministic verification of the sealed four-policy example at every ordinary allocation."""
from pathlib import Path
from time import perf_counter
import json
import torch

from neighbor_design import BATCH,N,K,KSET,mask,hybrids,verify,policy
from neighbor_inputs import read,settings,data,build,save_once
from neighbor_reader import split,ordinary
from probe import fingerprint
from cord_pack import bits


def sweep(b,ranks,f):
    results=[]
    for j in range(0,K+1,BATCH):
        ks=list(range(j,min(j+BATCH,K+1)))
        masks=[mask(ranks,k,f) for k in ks]
        rows=[[i,sum(t<N for t in v),sum(t>=N for t in v)] for i,v in enumerate(masks)]
        states=split(b,masks,rows)
        baseline=ordinary(b,masks)
        results.append(dict(ks=ks,states=states,baseline=baseline))
    return results


def dense(b):
    ids=[list(range(2*N))]
    return dict(states=split(b,ids,[[0,N,N]],True),baseline=ordinary(b,ids))


def runs(b,vectors,f,reverse=False,single=False):
    # Reconstruct the physical batch from scratch for every invocation.
    rows=[(name,k) for name in vectors for k in KSET]
    if reverse:
        rows=rows[::-1]
    out=[]
    for start in range(0,len(rows),1 if single else len(rows)):
        cases=rows[start:start+1] if single else rows
        choices=[mask(vectors[name],k,f) for name,k in cases]
        x,p=b.sparse(choices)
        packed=[dict(x=bits(x[i]),p=bits(p[:,i])) for i in range(len(cases))]
        del x,p
        schedule=[]
        tags=[]
        for i,(name,k) in enumerate(cases):
            actions=policy(k,f,i)
            for j in ([1,0] if reverse else [0,1]):
                schedule.append(actions[j])
                tags.append([name,k,j])
        # Singletons rebuild the prefill for each of the two distinct weights.
        if single:
            readings=[split(b,choices,[row],True) for row in schedule]
        else:
            readings=[split(b,choices,schedule,True)]
        plain=ordinary(b,choices)
        out.append(dict(cases=cases,packed=packed,schedule=schedule,tags=tags,readings=readings,baseline=plain))
    return out


@torch.inference_mode()
def main():
    a=settings(True)
    cfg,items,ranks=data(a,['neighbor_retest','neighbor_search','neighbor_both','neighbor_joint'])
    p=Path('wtsearch3')
    saved=read(p/'discovery.json')
    parent=read(p/'spec.json')
    assert parent['key']==cfg['key'] and parent['archive']==cfg['archive']
    assert parent['index']==cfg['index'] and parent['versions']==cfg['versions']
    assert all(cfg['sources'][k]==v for k,v in parent['sources'].items())
    from neighbor_joint import compose,certify
    frames=[read(p/f'{i:04d}.json') for i in range(72)]
    assert saved['digests']==[fingerprint(p/f'{i:04d}.json') for i in range(72)]
    proposal=compose(frames,ranks)
    proposal_file=a.out/'joint.json'
    save_once(proposal_file,proposal)
    variants=proposal['choice']['permutations']
    certify(variants,proposal['choice']['sides'])
    cfg.update(joint=fingerprint(proposal_file),sides=proposal['choice']['sides'])
    cfg.update(phase='verification',search=p.name,seal=fingerprint(p/'discovery.json'),
               controls=list(variants),keys=KSET,batch=BATCH,permutations=variants,
               parent=fingerprint(p/'spec.json'))
    save_once(a.out/'spec.json',cfg)
    tasks,evidence=build(a,cfg,items)
    started=perf_counter()
    total=2*len(variants)
    for f,b in enumerate(tasks):
        for j,(name,v) in enumerate(variants.items()):
            i=len(variants)*f+j
            path=a.out/f'{i:04d}.json'
            if not path.exists():
                t=perf_counter()
                result=sweep(b,v,f)
                ref=dense(b)
                save_once(path,dict(display=f,sort=name,evidence=evidence[f],sweep=result,
                                    full=ref,seconds=perf_counter()-t))
            elapsed=perf_counter()-started
            print(json.dumps(dict(block=i+1,total=total,seconds=round(elapsed,2),
               remaining=round(elapsed/(i+1)*(total-i-1)),peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
        t=perf_counter()
        path=a.out/f'checks{f}.json'
        if not path.exists():
            observed=dict(joint=runs(b,variants,f),reverse=runs(b,variants,f,reverse=True),
                          single=runs(b,variants,f,single=True),historical=runs(b,{k:ranks[k] for k in ('3b','7b')},f,single=True))
            save_once(path,dict(display=f,evidence=evidence[f],measurements=observed,seconds=perf_counter()-t))
    print('COMPLETE',flush=True)


if __name__=='__main__':
    main()
