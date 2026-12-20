"""Two physical histories, equal visible visual sets and crossed cache origins."""
from pathlib import Path
from hashlib import sha256
import argparse
import time
import json
import os
import torch
import transformers
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import fingerprint,save_json
from receipt_rates import load,get_inputs
from polar3 import inputs
from polar_design3 import inventory,layout
from one_gallery import One
from tail_design import CAP,N,WIDTHS,MODES,digest,totals,supports
from tail_checks import measured,development

EXTRA=('bundle_design','cord_probe','design','menu_score','mp_design','mp_run','mp_vision',
       'neighbor_reader','polar_run3','tail_design','tail_reader','tail_checks','tail_run')


def verify(source,tasks,split,smoke,index,stats):
    model=source[-1]+'b'
    detector=source[:-1]+'3'
    parents={}
    files={}
    versions=dict(torch=torch.__version__,transformers=transformers.__version__,
                  cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    for key in dict.fromkeys((detector,source)):
        p=Path(key)/'spec.json'
        parents[key]=fingerprint(p)
        spec=load(p)
        assert spec['index']==index and spec['stats']==stats and spec['versions']==versions
        assert spec['blocks']==len(tasks) and spec['revisions']==data.REVISIONS
        assert spec['split']==split and spec['smoke']==smoke and spec['model']==key[-1]+'b'
        assert spec['dataset']=='cord' and spec['cap']==CAP and spec['n']==N
        for name,sha in spec['sources'].items():
            assert name==Path(name).name
            folder=Path(data.__file__).parent if name in ('data.py','diversity.py','engine.py') else Path('.')
            assert fingerprint(folder/name)==files.setdefault(name,sha)==sha
    if model=='7b':assert spec['retriever']==detector and spec['signal']==parents[detector]
    for stem in EXTRA:
        name=stem+'.py'
        assert name not in files
        files[name]=fingerprint(name)
    return dict(model=model,source=source,origin=parents[source],retriever=detector,signal=parents[detector],
                parents=parents,sources=files,versions=versions,revisions=data.REVISIONS)


def prepare(e,imgs,pair,uid,filename,spec):
    source,detector=spec['source'],spec['retriever']
    refs={n:fingerprint(Path(n)/filename) for n in spec['parents']}
    original=load(Path(source)/filename)
    det=load(Path(detector)/filename)
    assert uid==original['key']==det['key'] and det['detector'] is None
    assert original['detector']==(None if source==detector else refs[detector])
    enc,prompts,info=get_inputs(e,imgs,pair,spec['smoke'],source==detector)
    assert original['uids']==det['uids']
    assert all(info[k]==original[k] for k in ('uids','weights','value','orders'))
    h,w=layout('cord')
    assert h*w==N and len(prompts)==4
    frames=[]
    for f,step in enumerate((1,-1)):
        features=torch.cat([z[0] for z in enc[::step]])
        order=info['orders'][f]
        before=det['orders'][f]
        assert order['flip']==before['flip']==f and len(before['signals'])==2
        collection=original['galleries'][f]
        assert collection['visual']==info['value'][::step]
        bases=[]
        for j,text in prompts:
            b=One(e,features,h,w,text,imgs[::step],spec['smoke'])
            prev=order['prompts'][j]
            assert b.user==prev['user']==before['prompts'][j]['user']
            assert prev['pack']==b.checks and prev['prompt_sha']==sha256(text.encode()).hexdigest()
            assert b.l-b.N==18 and b.pages==2
            for level in collection['levels']:
                item=level['answers'][j]
                assert item['key']==j and item['prompt_sha']==prev['prompt_sha'] and item['pack']==b.checks
                assert item['user_sha']==sha256(str(b.user).encode('ascii')).hexdigest()
            bases.append(b)
        panels=[]
        for k,i in zip(WIDTHS,(0,3),strict=True):
            plans=[supports(info['weights'][::step],k,d) for d in MODES]
            for d,t in enumerate(plans):
                assert t['physical'][0]['keep']==collection['levels'][i]['ids'][0]
                assert t['physical'][1]['keep']==collection['levels'][i]['ids'][d+1]
            panels.append(plans)
        frames.append((bases,panels))
    return frames,dict(parents=refs,encoding=digest(info),display_inputs=digest(det['orders']))


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def pair_run(e,path,imgs,pair,uid,spec,setup):
    t=stamp()
    def event(phase,**z):
        record=dict(phase=phase,**z)
        f.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
        f.flush()
    with path.with_suffix('.log').open('x') as f:
        event('begin')
        frames,info=prepare(e,imgs,pair,uid,path.name,spec)
        encode=stamp()-t
        event('ready',**info)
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
                    checks.append(z)
                    event('certified',sha=digest(z))
                controls.append(checks)
        extra=stamp()-t1 if spec['smoke'] else 0.
        event('end')
    row=dict(key=uid,**info,frames=out,controls=controls,setup=setup,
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
    assert a.out.name=='tail'+a.source[2:]
    a.out.mkdir(exist_ok=False)
    split='dev' if a.smoke else 'train'
    tasks,stats,index=inventory('.','cord',split)
    if a.smoke:tasks=tasks[:1]
    assert len(tasks)==(1 if a.smoke else 186)
    history=verify(a.source,tasks,split,a.smoke,index,stats)
    load_start=time.perf_counter()
    e=Engine(root_for(a.cache,MODELS[history['model']]))
    assert e.net.config.text_config._attn_implementation=='sdpa'
    assert e.net.get_input_embeddings().weight.dtype==torch.bfloat16
    load_seconds=stamp()-load_start
    spec=dict(**history,dataset='cord',offset=0,limit=a.limit,smoke=a.smoke,split=split,cap=CAP,
              backend='math',treatment='histories',blocks=len(tasks),questions=8*len(tasks),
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
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
