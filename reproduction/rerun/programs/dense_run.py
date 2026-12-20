"""Historical receipt calibration followed by the two prespecified integer grids."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os
from time import perf_counter
import torch
import transformers
from vtc import data
from vtc.data import root_for,MODELS
from vtc.engine import Engine
from probe import fingerprint,save_json
from receipt_rates import load,get_inputs
from polar_design3 import inventory,layout,pick
from polar3 import inputs
from one_gallery import One
from strength_run import display
from strength_design import recipe
from fraction_pack import gallery
from dense_reader import measure
from dense_design import (CAP,PROMPT,WIDTHS,EXTRA,plan,digest,parents,selection,
                          order,RANK,Progress)


def history(smoke,tasks,index,stats):
    a,b,i=parents(smoke)
    file=f"{i:04d}.json"
    specs={s:load(Path(s)/'spec.json') for s in (a,b)}
    records={s:fingerprint(Path(s)/file) for s in (a,b)}
    parents_sha={s:fingerprint(Path(s)/'spec.json') for s in (a,b)}
    versions=dict(torch=torch.__version__,transformers=transformers.__version__,
                  cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    sources={}
    for key,spec in specs.items():
        assert spec['index']==index and spec['stats']==stats
        assert spec['versions']==versions and spec['blocks']==len(tasks)
        assert spec['smoke']==smoke and spec['model']=='3b' and spec['cap']==CAP
        assert spec['dataset']=='cord' and spec['split']==('dev' if smoke else 'train')
        for name,s in spec['sources'].items():
            assert Path(name).name==name
            path=(Path(data.__file__).parent if name in ('data.py','engine.py','diversity.py') else Path('.'))/name
            assert fingerprint(path)==sources.setdefault(name,s)==s
    assert specs[a]['revisions']==data.REVISIONS
    assert specs[b]['source']==a and specs[b]['parents']=={a:parents_sha[a]}
    assert specs[b]['settings']==[recipe(k) for k in WIDTHS]
    for name in EXTRA:
        assert name not in sources
        sources[name]=fingerprint(name)
    old=load(Path(a)/file)
    repeated=load(Path(b)/file)
    assert repeated['parents']=={a:records[a]}
    assert old['detector'] is None and old['key']==repeated['key']==tasks[i][0]
    for k in ('uids','value'):
        assert old[k]==repeated[k]
    return old,repeated,dict(sources=sources,versions=versions,revisions=data.REVISIONS,
                             parent_files=records,parents=parents_sha,eos=specs[b]['eos'])


def exact(out,what,got,wanted):
    if digest(got)!=digest(wanted):
        save_json(out/('mismatch_'+what+'.json'),dict(got=got,reference=wanted))
        raise ValueError('failed historical comparison '+what)


def calibrate(e,out,smoke,imgs,pair,old,repeated):
    h,w=layout('cord')
    enc,prompts,info=get_inputs(e,imgs,pair,smoke,True)
    for k in ('weights','value','uids','orders'):
        exact(out,k,info[k],old[k])
    def reject(obj):
        save_json(out/'mismatch_reverse.json',obj)
        raise ValueError('historical reverse check')
    frames=[]
    j,q=prompts[PROMPT]
    assert j==PROMPT
    for orient in ([0,1] if smoke else [0]):
        step=1-2*orient
        images=imgs[::step]
        features=enc[::step]
        record=old['galleries'][orient]
        before=repeated['galleries'][orient]
        original=gallery(e,images,features,h,w,prompts,smoke,reject,CAP)
        exact(out,'sweep'+str(orient),original,record)
        repeat=display(e,images,features,prompts,record,smoke)
        exact(out,'expanded'+str(orient),repeat,before)
        b=One(e,torch.cat([v[0] for v in features]),h,w,q,images,smoke)
        prompt=old['orders'][orient]['prompts'][j]
        assert b.user==prompt['user'] and prompt['neg']==1
        text=sha256(q.encode()).hexdigest()
        user=sha256(str(b.user).encode('ascii')).hexdigest()
        assert text==prompt['prompt_sha'] and prompt['pack']==b.checks
        for level in original['levels']+repeat['levels']:
            prev=level['answers'][j]
            assert (prev['key'],prev['user_sha'],prev['prompt_sha'],prev['pack'])==(j,user,text,b.checks)
        scores=old['orders'][orient]['signals'][prompt['name']]['ll']['scores']
        slot=pick(scores,True)
        if not smoke:assert slot==1
        frames.append((b,order(old['weights'][::step]),dict(orient=orient,prompt=j,slot=slot,
            sweep=digest(original),repeat=digest(repeat),user_sha=user,prompt_sha=text,pack=b.checks)))
    if smoke:assert {frame[2]['slot'] for frame in frames}=={0,1}
    return frames


@torch.inference_mode()
def main():
    start=perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    opt=p.parse_args()
    if not __debug__:raise RuntimeError('enable assertions')
    os.umask(0o077)
    out=opt.out
    smoke=opt.smoke
    assert out.name==('dlsm3' if smoke else 'dlcase3')
    out.mkdir(exist_ok=False)
    with Progress(out) as progress:
        execute(start,opt,out,smoke,progress)
    print('COMPLETE',flush=True)


def execute(start,opt,out,smoke,progress):
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    split='dev' if smoke else 'train'
    tasks,stats,index=inventory('.','cord',split)
    if smoke:tasks=tasks[:1]
    i,(uid,pair)=selection(tasks,smoke)
    old,repeated,meta=history(smoke,tasks,index,stats)
    manifest=plan(smoke)
    spec=dict(model='3b',dataset='cord',split=split,smoke=smoke,answer_informed=True,
              treatment='dense',blocks=1,questions=2 if smoke else 1,
              prompt=PROMPT,orientations=[0,1] if smoke else [0],block=i,
              rank=0 if smoke else RANK,cap=CAP,index=index,stats=stats,backend='math',
              manifest=manifest,manifest_sha=digest(manifest),**meta)
    save_json(out/'spec.json',spec)
    e=Engine(root_for(opt.cache,MODELS['3b']))
    assert sorted(e.eos)==spec['eos']
    assert e.net.config.text_config._attn_implementation=='sdpa'
    assert e.net.get_input_embeddings().weight.dtype==torch.bfloat16
    images=inputs([(uid,pair)],'cord')
    imgs=[images[row['uid']] for row in pair]
    assert old['uids']==[row['uid'] for row in pair]
    progress.mark('calibration')
    frames=calibrate(e,out,smoke,imgs,pair,old,repeated)
    torch.cuda.synchronize()
    setup=perf_counter()-start
    print(json.dumps(dict(calibrated=len(frames),setup=setup,plan=spec['manifest_sha'])),flush=True)
    results=[]
    for b,rank,detail in frames:
        entries=[]
        for group in manifest:
            series=measure(e,b,detail['slot'],rank,group,smoke,progress,detail['orient'])
            entries.append(series)
            print(json.dumps(dict(orientation=detail['orient'],layout=group['layout'],k=group['k'],
                                  calls=len(series['batches']),seconds=perf_counter()-start)),flush=True)
        results.append(dict(**detail,measurements=entries))
    progress.mark('archive')
    save_json(out/'0000.json',dict(key=uid,frames=results,setup=setup,seconds=perf_counter()-start,
                                   peak_MB=round(torch.cuda.max_memory_allocated()/1.e6)))


if __name__=='__main__':main()
