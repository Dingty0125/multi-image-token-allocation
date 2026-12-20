"""Receipt likelihood panel. Preserve exact long records and score two fresh 24-site previews."""
from pathlib import Path
from hashlib import sha256
import argparse,json,os,time
import torch,transformers
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import fingerprint,save_json
from polar3 import inputs
from polar_design3 import inventory,pick
from receipt_rates import get_inputs,load
from query_page import likelihood
from mp_design import ranking
from cord_pack import encode
from cue_proof import H,W,INSTRUCTION,separate


def choose(e,enc,names,order,smoke,trace):
    # Only ordered image features and visible cue strings enter the selector.
    assert len(enc)==2 and H*W==384 and len(names)==len(set(names))==2
    values=torch.cat([a[0] for a in enc])
    rank=[ranking(a[1].tolist()) for a in enc]
    tasks=[(cue,k) for cue in names for k in (48,24)]
    masks={str(k):[sorted(384*j+i for i in r[:k]) for j,r in enumerate(rank)] for k in (48,24)}
    prefix=encode(e,e.template(INSTRUCTION))
    assert prefix.count(e.image_id)==1 and len(prefix)==42
    records={}
    for cue,k in tasks:
        trace.update(stage='score',flip=order,width=k,cue_sha=sha256(cue.encode()).hexdigest())
        ids=encode(e,cue)
        assert ids and e.image_id not in ids
        row=records.setdefault(cue,dict(target=ids))
        z=likelihood(e,values,masks[str(k)],H,W,cue,INSTRUCTION,smoke)
        trace.update(record=z)
        assert z['aligned'] and z['steps']==len(ids) and z['prefix']==41 and z['visual']==2*k
        assert z['extra_text']==2*(41+len(ids)) and z['rank'][0]==pick(z['scores'])
        row[str(k)]=dict(ll=z,choices=[pick(z['scores'],b) for b in (False,True)])
    return dict(flip=order,masks=masks,records=records,prefix=prefix)


def check(e,enc,imgs,data,trace):
    values=torch.cat([a[0] for a in enc])
    tasks=[(cue,k) for cue in data['records'] for k in ('48','24')]
    for cue,k in reversed(tasks):
        bank=data['masks'][k]
        row=data['records'][cue][k]
        trace.update(stage='reverse',flip=data['flip'],width=k,cue_sha=sha256(cue.encode()).hexdigest())
        z=likelihood(e,values,bank,H,W,cue,INSTRUCTION,True)
        trace.update(replay=z)
        assert row['ll']==z
        trace.update(stage='independent')
        ref=separate(e,imgs,values,bank,cue,z,trace)
        assert ref['max_token']<.002
        assert [pick(ref['scores'],b) for b in (False,True)]==row['choices']
        row['proof']=ref


def trial(e,imgs,rows,a,prior,trace):
    trace.update(stage='inputs')
    tic=time.perf_counter()
    enc,_,info=get_inputs(e,imgs,rows,a.smoke,False)
    for key in ('uids','weights','value'):
        assert info[key]==prior[key]
    result=[]
    assert len(prior['orders'])==len(info['orders'])==2
    for f,s in enumerate((1,-1)):
        target=prior['orders'][f]
        current=info['orders'][f]
        assert current['flip']==target['flip']==f and current['prompts']==target['prompts']
        names=list(dict.fromkeys(v['name'] for v in current['prompts']))
        z=choose(e,enc[::s],names,f,a.smoke,trace)
        trace.update(stage='anchor',observed=z)
        assert z['masks']['48']==current['preview']==target['preview']
        assert z['records'].keys()==target['signals'].keys()
        for cue,r in z['records'].items():
            assert r['48']['ll']==target['signals'][cue]['ll']
        result.append(z)
    torch.cuda.synchronize()
    duration=time.perf_counter()-tic
    if a.smoke:
        for f,s in enumerate((1,-1)):
            check(e,enc[::s],imgs[::s],result[f],trace)
    trace.update(stage='permutation')
    for cue,entry in result[0]['records'].items():
        rev=result[1]['records'][cue]
        assert entry['target']==rev['target']
        for k in ('48','24'):
            for key in ('logp','scores'):
                assert entry[k]['ll'][key]==rev[k]['ll'][key][::-1]
    return dict(value=info['value'],orders=result,seconds=duration)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','out','source'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.offset==0 and a.limit==int(a.smoke)
    assert str(a.source)==('rksm3' if a.smoke else 'rktrain3')
    assert [pick([0.,0.],b) for b in (False,True)]==[0,0]
    os.umask(0o077)
    torch.set_num_threads(2)
    split='dev' if a.smoke else 'train'
    pairs,stats,index=inventory('.','cord',split)
    if a.smoke:pairs=pairs[:1]
    assert len(pairs)==(1 if a.smoke else 186)
    prev=load(a.source/'spec.json')
    assert prev['model']=='3b' and prev['split']==split and prev['smoke']==a.smoke
    assert prev['revisions']==data.REVISIONS and prev['stats']==stats and prev['index']==index
    vers=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    assert vers==prev['versions']
    for name,v in prev['sources'].items():
        assert name==Path(name).name
        directory=Path(data.__file__).parent if name in ('data.py','engine.py','diversity.py') else Path('.')
        assert v==fingerprint(directory/name)
    modules=('cue_run','cue_proof','polar_run3','cord_probe','menu_score','mp_vision','mp_run','design',
             'mp_design','bundle_design')
    sources={**prev['sources'],**{k+'.py':fingerprint(Path(k+'.py')) for k in modules}}
    spec=dict(dataset='cord',model='3b',split=split,limit=a.limit,offset=0,smoke=a.smoke,
              blocks=len(pairs),questions=8*len(pairs),stats=stats,index=index,versions=vers,revisions=data.REVISIONS,
              candidates=2,widths=[48,24],per_width=4*len(pairs),backend='default_sdpa',source=str(a.source),
              origin=fingerprint(a.source/'spec.json'),sources=sources)
    a.out.mkdir(exist_ok=True)
    target=a.out/'spec.json'
    if target.exists():assert load(target)==spec
    else:save_json(target,spec)
    print('config',fingerprint(target),flush=True)
    e=Engine(root_for(a.cache,MODELS['3b']))
    assert e.net.config.text_config._attn_implementation=='sdpa'
    images=inputs(pairs,'cord')
    start=time.perf_counter()
    done=0
    for i,(uid,rows) in enumerate(pairs):
        path=a.out/f'{i:04d}.json'
        source=a.source/path.name
        prev=load(source)
        assert prev['key']==uid
        signature=fingerprint(source)
        if path.exists():
            old=load(path)
            assert old['key']==uid and old['anchor']==signature
            continue
        imgs=[images[r['uid']] for r in rows]
        trace=dict(key=uid)
        try:
            if a.smoke:
                enc,_,info=get_inputs(e,imgs,rows,False,False)
                names=list(dict.fromkeys(v['name'] for v in info['orders'][0]['prompts']))
                choose(e,enc,names,0,False,trace)
                torch.cuda.synchronize()
                trace=dict(key=uid)
            result=trial(e,imgs,rows,a,prev,trace)
        except Exception:
            save_json(a.out/('mismatch_'+path.name),trace)
            raise
        save_json(path,dict(key=uid,anchor=signature,**result))
        dt=time.perf_counter()-start
        done+=1
        print(json.dumps(dict(block=i+1,total=len(pairs),seconds=round(dt,2),remaining=round(dt/done*(len(pairs)-i-1)),
                              peak_MB=round(torch.cuda.max_memory_allocated()/1e6))),flush=True)
    print('COMPLETE',flush=True)

if __name__=='__main__':main()
