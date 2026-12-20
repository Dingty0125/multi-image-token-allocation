"""Postselection answer experiment on whole documents. Relies only on pixel and request inventory."""
import argparse,os,json
from time import perf_counter
from pathlib import Path
import torch
from vtc import data
from vtc.engine import Engine
from probe import save_json,fingerprint
import document_draw as design
import document_run as prev
from document_inputs import get_inputs,pixels,key
from document_reader import collect

DRAW=Path('answer-draw.json')
LOCK='58ff9029f5d9f790e6f2c339d478d14408757ff3e93ab385743956c85749fb9d'
NAMES=('document_draw.py','document_native.py','document_reader.py','document_answer.py')
SOURCE={'dev':Path('lfsm3'),'full':Path('lfeval3'),'limited':Path('lfeval3')}


def specification(mode):
    dev=mode=='dev'
    folder=SOURCE[mode]
    parent,expected=prev.config(dev)
    assert parent==prev.read(folder/'spec.json')
    assert fingerprint(DRAW)==LOCK
    sample=prev.read(DRAW)
    assert design.validate(sample,design.shape(prev.read(prev.IDENTITY)))==LOCK
    sources=parent['sources'].copy()
    for name in NAMES:
        assert name not in sources
        sources[name]=fingerprint(name)
    parents={folder.name:fingerprint(folder/'spec.json')}
    decision=dict(mode=mode,draw=LOCK,answers=384,prefill=192,limit=32,
                  eos=prev.read(prev.PARENT)['eos'])
    spec=dict(sources=sources,smoke=dev,model='3b',split='dev' if dev else 'eval',
              treatment='document-answer',parents=parents,revisions=parent['revisions'],
              versions=parent['versions'],extras=parent['extras'],blocks=parent['blocks'],
              order=list(prev.ORDER),index=parent['index'],inventory=parent['inventory'],
              inputs=parent['inputs'],design=decision)
    return spec,expected,sample


@torch.inference_mode()
def run(args):
    start=perf_counter()
    torch.set_num_threads(2)
    assert os.environ.get('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    spec,expected,draw=specification(args.mode)
    smoke=spec['smoke']
    out=args.out
    out.mkdir()
    save_json(out/'spec.json',spec)
    print('setup',spec['blocks'],spec['design']['mode'],fingerprint(out/'spec.json'),flush=True)
    groups={}
    for k in prev.ORDER:
        groups[k]=get_inputs(k,args.root,prev.read(prev.INDEX)['rows'],prev.read(prev.ARCHIVE),smoke)
        for item,meta in zip(groups[k],expected[k],strict=True):
            assert (item[0],item[1])==(meta['index'],meta['unit'])
            assert [key(w) for w in item[3]]==[r['key'] for r in meta['questions']]
            assert len(item[2])==len(meta['positions'])
    setup=perf_counter()-start
    eng=Engine(data.root_for(args.cache,data.MODELS['3b']))
    assert sorted(set(eng.eos))==spec['design']['eos']==[151643,151645]
    assert eng.net.config.text_config._attn_implementation=='sdpa'
    torch.cuda.synchronize()
    load=perf_counter()-start-setup
    print('inputs',round(setup,2),'model',round(load,2),flush=True)
    seen=calls=0
    for k in prev.ORDER:
        for seq,(item,meta) in enumerate(zip(groups[k],expected[k],strict=True)):
            begin=perf_counter()
            file=SOURCE[args.mode]/f'{seen:04d}.json'
            baseline=prev.read(file)
            prev.validate(baseline,k,meta,seen)
            n=len(item[3])
            m=len(item[2])
            selected=[v['original']['rank'][0] for v in baseline['queries']]
            assert len(selected)==n
            if smoke:
                assert n==1
                cells=[sorted({0,m-1,selected[0]})]
            else:
                plan=design.assign(selected,m,draw[k][seq],args.mode)
                cells=[v['cols'] for v in plan]
            info=collect(eng,pixels(k,args.root,item),item[3],cells,baseline['visual'],baseline['pixels'],
                         smoke,9 if k=='external' else 6)
            assert info['inputs']==[t['visible'] for t in baseline['queries']]
            entry=dict(**info,id=seen,panel=k,input=item[0],unit=item[1],parent=fingerprint(file),
                       choices=selected,cells=cells,model_seconds=load,inputs_seconds=setup,
                       seconds=perf_counter()-begin)
            save_json(out/f'{seen:04d}.json',entry)
            seen+=1
            count=sum(map(len,cells))
            calls+=count
            elapsed=perf_counter()-start
            print(json.dumps(dict(block=seen,total=spec['blocks'],panel=k,pages=len(entry['pages']),
                       calls=count,accumulated=calls,seconds=round(elapsed,2),
                       remaining=round((spec['blocks']-seen)*elapsed/seen),
                       peak_MB=torch.cuda.max_memory_allocated()//(2**20))),flush=True)
    assert seen==spec['blocks'] and (smoke or calls<=design.LIMITS[args.mode])
    print('COMPLETE',round(perf_counter()-start,2),calls,flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=tuple(SOURCE),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('public-long'))
    run(p.parse_args())
