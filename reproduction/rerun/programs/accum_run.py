"""Matched visual interventions with the BF16 reduction permission disabled during reader calls."""
from pathlib import Path
from contextlib import contextmanager
import argparse,time,json,os
import torch
from tail_run import (Engine,MODELS,root_for,save_json,fingerprint,inputs,inventory,prepare,
                      verify,stamp,measured,development,digest,CAP,totals,WIDTHS,MODES,load)
from operand_diagnostic import reduced,reduction
from split_reference import run_ref,independent
from tail_reader import Guard,Embeddings

SUPPLEMENT=('accum_run.py','operand_diagnostic.py','split_reference.py')


def precision(enabled):
    assert reduced() is enabled and not torch.backends.cuda.matmul.allow_tf32
    return enabled


@contextmanager
def guarded(net,event):
    """Scope all experimental reader calls to this context. Generation, reference and controls included."""
    precision(True)
    seen=[0]
    def check(module,args):
        precision(False)
        seen[0]+=1
    try:
        with reduction(False):
            handle=net.register_forward_pre_hook(check)
            try:
                event('guarded',reduced=precision(False))
                yield seen
                assert seen[0]>0
            finally:
                handle.remove()
    finally:
        event('restored',reduced=precision(True),calls=seen[0])


def compare(measure,native):
    d=native['math']
    for label in ('cos','top','max_abs'):
        assert [x[label] for x in measure['records']]==d[label]
    for label in ('tokens','gaps'):
        assert measure[label]==[x[label] for x in native['split']['answers']]
    assert measure['first']==[x['tokens'][0] for x in d['output']['answers']]
    assert measure['direct_gap']==[x['margin'] for x in d['output']['answers']]


def additional(b,plans,weights,offset,event,cap=CAP):
    """An independent replay of all 18 unit-control rows after each control grid."""
    precision(False)
    k=plans[0]['k']
    cores=[]
    measures=[]
    def progress(phase,record):
        assert phase=='matched'
        event('matched',slot=len(measures),record=record)
        measures.append(record)
    for d in MODES:
        r,sites,src=independent(weights,k,d)
        assert r==plans[d]['core']
        cores.append(r)
        wrapped=Embeddings(b,plans[d]['physical'])
        assert wrapped.choices==sites and [z['values'] for z in plans[d]['physical']]==src
        bank=Guard(wrapped,sites)
        check=run_ref(b,sites,src,bank,wrapped,progress,cap=cap)
        compare(check,offset['native'][d])
        del bank
    core=Guard(b,cores)
    check=run_ref(b,cores,cores,core,b,progress,cap=cap)
    compare(check,offset['native'][-1])
    assert len(measures)==3
    precision(False)
    return measures


def pair_run(e,path,imgs,pair,uid,spec,setup):
    t=stamp()
    def event(phase,**z):
        record=dict(phase=phase,**z)
        f.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
        f.flush()
    with path.with_suffix('.log').open('x') as f:
        event('begin',reduced=precision(True))
        frames,info=prepare(e,imgs,pair,uid,path.name,spec)
        encode=stamp()-t
        event('ready',**info)
        precision(True)
        if spec['smoke']:weights=load(Path(spec['source'])/path.name)['weights']
        with guarded(e.net,event) as seen:
            out=[]
            elapsed=[]
            for flip,(bases,panels) in enumerate(frames):
                display=[]
                for plans in panels:
                    start=stamp()
                    event('grid',flip=flip,k=plans[0]['k'])
                    z=measured(bases,plans,event)
                    display.append(z)
                    elapsed.append(stamp()-start)
                    event('sealed',sha=digest(z))
                out.append(display)
            t1=stamp()
            normal=t1-t
            peak=round(torch.cuda.max_memory_allocated()/1e6)
            controls=[]
            if spec['smoke']:
                for flip,(bases,panels) in enumerate(frames):
                    checks=[]
                    for j,plans in enumerate(panels):
                        event('control',flip=flip,k=plans[0]['k'])
                        z=development(bases[0],plans,out[flip][j],flip==0,event)
                        z['replay']=additional(bases[0],plans,weights[::1-2*flip],z,event)
                        checks.append(z)
                        event('certified',sha=digest(z))
                    controls.append(checks)
            extra=stamp()-t1 if spec['smoke'] else 0.
        event('end')
    row=dict(key=uid,reader_calls=seen[0],**info,frames=out,controls=controls,setup=setup,
             encode=encode,grids=elapsed,normal=normal,extra=extra,seconds=normal+extra,
             primary_MB=peak,peak_MB=round(torch.cuda.max_memory_allocated()/1e6),
             log=fingerprint(path.with_suffix('.log')))
    save_json(path,row)
    return {k:row[k] for k in ('normal','primary_MB','extra','peak_MB','encode','grids')}


@torch.inference_mode()
def main():
    start=time.perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',choices=['rksm3','rksm7','rktrain3','rktrain7'],required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    os.umask(0o077)
    if not __debug__:raise RuntimeError('enable assertions')
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.offset==0 and a.limit==int(a.smoke) and a.smoke==('sm' in a.source)
    assert a.out.name=='acc'+a.source[2:]
    a.out.mkdir(exist_ok=False)
    split='dev' if a.smoke else 'train'
    tasks,stats,index=inventory('.','cord',split)
    if a.smoke:tasks=tasks[:1]
    assert len(tasks)==(1 if a.smoke else 186)
    history=verify(a.source,tasks,split,a.smoke,index,stats)
    for name in SUPPLEMENT:
        assert name not in history['sources']
        history['sources'][name]=fingerprint(name)
    init=precision(True)
    load_start=time.perf_counter()
    e=Engine(root_for(a.cache,MODELS[history['model']]))
    assert e.net.config.text_config._attn_implementation=='sdpa'
    assert e.net.get_input_embeddings().weight.dtype==torch.bfloat16
    load_seconds=stamp()-load_start
    spec=dict(**history,dataset='cord',offset=0,limit=a.limit,smoke=a.smoke,split=split,cap=CAP,
              backend='math',treatment='reduction_off',initial=init,reader_reduced=False,
              tf32=False,blocks=len(tasks),questions=8*len(tasks),
              eos=sorted(e.eos),stats=stats,index=index,settings=[totals(k) for k in WIDTHS])
    save_json(a.out/'spec.json',spec)
    images=inputs(tasks,'cord')
    setup=stamp()-start
    print(json.dumps(dict(setup=setup,load=load_seconds,manifest=fingerprint(a.out/'spec.json'))),flush=True)
    tic=time.perf_counter()
    for i,(uid,pair) in enumerate(tasks):
        path=a.out/f'{i:04d}.json'
        imgs=[images[v['uid']] for v in pair]
        record=pair_run(e,path,imgs,pair,uid,spec,setup)
        elapsed=stamp()-tic
        print(json.dumps(dict(block=i+1,total=len(tasks),elapsed=elapsed,
                        remaining=round(elapsed*(len(tasks)-i-1)/(i+1)),
                        sha=fingerprint(path),**record)),flush=True)
    precision(True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
