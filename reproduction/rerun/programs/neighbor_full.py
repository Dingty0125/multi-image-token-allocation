"""Construct the complete ordinary hard-answer comparison for locked priorities."""
from pathlib import Path
from time import perf_counter
import json
import torch

from neighbor_inputs import read,settings,data,build,save_once
from neighbor_reader import split,ordinary
from neighbor_joint import certify
from neighbor_plane import active,folder,challenge
from probe import fingerprint


def test(b,variants,counts,flip,observed,extra):
    reps,masks=folder(variants,counts,flip,observed)
    sizes=list(counts[::1-2*flip])
    recipe=[[i,*sizes] for i in range(len(masks))]
    values=split(b,masks,recipe,extra)
    result=dict(counts=counts,reps=reps,paired=values)
    if extra:
        result.update(plain=ordinary(b,masks),single=[],native=[])
        for row in masks:
            result['single'].append(split(b,[row],[[0,*sizes]],True))
            result['native'].append(ordinary(b,[row]))
    return result


@torch.inference_mode()
def main():
    a=settings(True)
    modules=['neighbor_search','neighbor_retest','neighbor_joint','neighbor_both','neighbor_plane','neighbor_full']
    cfg,items,ranks=data(a,modules)
    sources=['wtretest3','wtjoint3']
    series=[]
    for key in sources:
        p=Path(key)/'spec.json'
        parent=read(p)
        assert parent['key']==cfg['key'] and parent['archive']==cfg['archive']
        assert parent['index']==cfg['index'] and parent['versions']==cfg['versions']
        assert all(cfg['sources'][k]==h for k,h in parent['sources'].items())
        if key=='wtjoint3':
            sides=parent['sides']
            assert parent['joint']==fingerprint(p.parent/'joint.json')
        else:
            disc=Path(parent['search'])/'discovery.json'
            assert parent['seal']==fingerprint(disc)
            sides=[read(disc)['choice']['side']]*2
        perms=parent['permutations']
        certify(perms,sides)
        series.append(dict(source=key,origin_hash=fingerprint(p),sides=sides,permutations=perms))
    cfg.update(phase='all_counts',locked=series)
    save_once(a.out/'spec.json',cfg)
    tasks,evidence=build(a,cfg,items)
    started=perf_counter()
    completed=0
    size=2*sum(len(active(v['sides'])) for v in series)
    for j,v in enumerate(series):
        for flip,b in enumerate(tasks):
            parent=read(Path(v['source'])/f'checks{flip}.json')
            assert evidence[flip]==parent['evidence']
            cases=list(sorted(active(v['sides']).items()))
            for slot,lo in enumerate(range(0,len(cases),32)):
                path=a.out/f'{j}{flip}{slot:02d}.json'
                part=cases[lo:lo+32]
                if not path.exists():
                    t=perf_counter()
                    rows=[test(b,v['permutations'],p,flip,obs,challenge(p,obs)) for p,obs in part]
                    save_once(path,dict(display=flip,source=v['source'],evidence=evidence[flip],rows=rows,
                                        seconds=perf_counter()-t))
                completed+=len(part)
                elapsed=perf_counter()-started
                print(json.dumps(dict(block=completed,total=size,seconds=round(elapsed,2),
                    remaining=round(elapsed/completed*(size-completed)),
                    peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    assert size==completed
    print('COMPLETE',flush=True)


if __name__=='__main__':
    main()
