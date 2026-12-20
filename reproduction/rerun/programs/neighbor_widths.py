"""Check every split that can differ at fixed additional widths, after freezing a witness."""
from pathlib import Path
from time import perf_counter
import json
import torch

from neighbor_design import N,T,K,KSET,hybrids,sorted_ids
from neighbor_reader import ordinary,split
from neighbor_inputs import read,settings,data,build,save_once
from probe import fingerprint

BUDGETS=(96,192,288,384,287,289)


def run(b,f,perms,side,width,rank):
    unchanging=width-rank
    assert 0<=unchanging<=N
    def compose(v):
        return sorted_ids([row[:rank if j==side else unchanging] for j,row in enumerate(v)],f)
    ids=[compose(v) for v in perms]
    assert all(len(row)==width for row in ids) and len(set(ids[0])^set(ids[1]))==2
    def session(masks):
        recipes=[]
        for j,row in enumerate(masks):
            z=sum(i<N for i in row)
            recipes.append([j,z,width-z])
        return dict(split=split(b,masks,recipes,True),plain=ordinary(b,masks))
    return dict(width=width,rank=rank,target=rank if side==T else unchanging,ids=ids,
                pair=session(ids),single=[session([row]) for row in ids])


@torch.inference_mode()
def main():
    a=settings(True)
    cfg,items,ranks=data(a,['neighbor_widths','neighbor_search','neighbor_retest'])
    p=Path('wtsearch3')
    sealed=read(p/'discovery.json')
    parent=read(p/'spec.json')
    verification=Path('wtretest3')/'spec.json'
    meta=read(verification)
    assert meta['key']==parent['key']==cfg['key'] and parent['archive']==cfg['archive']==meta['archive']
    assert meta['seal']==fingerprint(p/'discovery.json')
    assert all(cfg['sources'][k]==h for k,h in meta['sources'].items())
    assert meta['index']==cfg['index'] and meta['versions']==cfg['versions']
    side=sealed['choice']['side']
    variants=sealed['permutations']
    assert hybrids(variants,side)==meta['permutations']==sealed['hybrids']
    at=sorted(k if side==T else K-k for k in KSET)
    cfg.update(phase='widths',search=p.name,seal=meta['seal'],widths=BUDGETS,side=side,ranks=at,
               verification=fingerprint(verification),parent=meta['parent'])
    save_once(a.out/'spec.json',cfg)
    tasks,evidence=build(a,cfg,items)
    tic=perf_counter()
    for flip,b in enumerate(tasks):
        path=a.out/f'{flip:04d}.json'
        if not path.exists():
            t=perf_counter()
            rows=[run(b,flip,variants,side,width,r) for width in BUDGETS for r in at if r<=width]
            save_once(path,dict(display=flip,evidence=evidence[flip],rows=rows,seconds=perf_counter()-t))
        print(json.dumps(dict(block=flip+1,total=2,seconds=round(perf_counter()-tic,3),
                         peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':
    main()
