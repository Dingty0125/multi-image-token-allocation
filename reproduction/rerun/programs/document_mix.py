"""Original two-page questions, separate frozen saliency, unmodified single-request decoder."""
from hashlib import sha256
from pathlib import Path
import os,time,json,argparse
import torch,transformers
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import save_json,fingerprint
from native_pairs2 import read
from native_pairs_design import selection,subset
from mp_design import H,W,cue
from mp_index import DB
from preview_execution import features,select,inputs,read_one
from ordinary_proof3 import official
from cord_pack import bits
from bundle_pack import user_template
from one_gallery import One
from document_mix_design import design,NAMES,OVERLAP


def anchor(e,images,prompt,single,old,state):
    state.update(stage='development_full')
    separate=read_one(e,(single.x,single.pos))
    prev=old['answers']['dense']
    state.update(dense_expected=prev,dense_actual=separate)
    assert all(prev[k]==v for k,v in separate.items())
    raw=e.proc(text=[user_template(e,prompt,2)],images=images,padding=False,
               return_tensors='pt',do_resize=False)
    pix=raw.pixel_values.to(e.device)
    grid=raw.image_grid_thw.to(e.device)
    assert torch.equal(pix,torch.cat([e.pixels(image)[0] for image in images]))
    assert grid.tolist()==[[1,2*H,2*W]]*2
    joint=torch.cat(e.net.get_image_features(pix,grid))
    full=One(e,joint,H,W,prompt,images,True)
    assert torch.equal(full.ids,single.ids) and torch.equal(full.pos,single.pos)
    assert full.checks==single.checks
    y=read_one(e,(full.x,full.pos))
    state.update(stage='development_official',separate=separate,joint=y)
    check=official(e,images,prompt,False,full,y,32)
    state['stock']=check
    assert check['top1'] and check['same'] and check['exact_vision'] and check['cos']>.99
    assert check['manual_x']==check['official_x']==bits(full.x)
    assert check['generated']==check['manual']==y['tokens']
    return dict(separate=separate,joint=y,official=check,single_sha=bits(single.x),
                visual_sha=bits(joint),joint_sha=bits(full.x))


def responses(e,images,requests,metadata,preview,prior,smoke,state):
    state.update(stage='features')
    values,w,ranks=features(e,images,True)
    assert w==metadata['weights']
    assert [bits(v) for v in values.split(768)]==metadata['visual']==preview['visual']
    masks=[design(w,s) for s in (0,1)]
    answers=[]
    for (qid,text),p,old in zip(requests,preview['questions'],prior['questions'],strict=True):
        state.update(stage='preview',request=len(answers))
        h=sha256(text.encode()).hexdigest()
        assert qid==old['qid']==p['qid'] and h==p['question_sha']==old['qsha']
        short=select(e,values,ranks,192,text,smoke)
        state.update(selection_actual=short,selection_expected=old['small'],route_expected=p['small'])
        assert short==old['small']==p['small']
        slot=short['rank'][0]
        assert slot==int(short['scores'][1]>short['scores'][0])
        prompt=cue(text)
        b=One(e,values,H,W,prompt,images,smoke)
        assert b.checks==old['pack']
        dev=anchor(e,images,prompt,b,old,state) if smoke else {}
        out={}
        for name in NAMES:
            state.update(stage='ordinary',arm=name)
            ids=masks[slot][name]
            x,pos=b.sparse([ids])
            assert pos.shape[-1]==x.shape[1]==len(ids)+len(b.non)
            if name in OVERLAP:
                base=old['answers'][OVERLAP[name]]
                assert ids==base['ids']
            prediction=read_one(e,(x,pos))
            if smoke and name in OVERLAP:
                state.update(stage='matched',actual=prediction,expected=base)
                assert all(base[k]==v for k,v in prediction.items())
            out[name]=dict(pos_sha=bits(pos),**prediction)
        answers.append(dict(qid=qid,qsha=h,pack=b.checks,slot=slot,short=short,answers=out,checks=dev))
    return dict(masks=masks,questions=answers)


@torch.inference_mode()
def main():
    if not __debug__:raise RuntimeError('assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',choices=['pasm3','paeval3'],required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.offset==0 and a.limit==int(a.smoke) and a.smoke==(a.source=='pasm3')
    path=Path('mp_data/index.json')
    idx=read(path)
    assert idx['dataset']==DB and all(fingerprint(n)==h for n,h in idx['sources'].items())
    cohort=selection(idx['rows'],a.smoke,0,a.limit)
    n=len(subset(cohort))
    assert (len(cohort),n)==((1,1) if a.smoke else (173,834))
    keys=(a.source,'pw'+a.source[2:],'mpp'+a.source[2:])
    versions=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    parents={k:fingerprint(Path(k)/'spec.json') for k in keys}
    files={}
    for j,key in enumerate(keys):
        previous=read(Path(key)/'spec.json')
        assert previous['index']==fingerprint(path) and previous['model']=='3b'
        assert previous['blocks']==len(cohort) and previous['smoke']==a.smoke and previous['versions']==versions
        if j<2:
            assert previous['source']==keys[j+1] and previous['origin']==parents[keys[j+1]]
        else:assert previous['revisions']==data.REVISIONS
        for name,h in previous['sources'].items():
            assert name==Path(name).name
            d=Path(data.__file__).parent if name in ('engine.py','data.py','diversity.py') else Path('.')
            assert fingerprint(d/name)==files.setdefault(name,h)==h
    for name in ('document_mix.py','document_mix_design.py','ordinary_proof3.py'):
        files[name]=fingerprint(name)
    e=Engine(root_for(a.cache,MODELS['3b']))
    assert e.net.config.text_config._attn_implementation=='sdpa'
    spec=dict(source=a.source,model='3b',split='dev' if a.smoke else 'eval',dataset='mp',
              blocks=len(cohort),questions=n,smoke=a.smoke,offset=0,limit=a.limit,versions=versions,
              sources=files,origin=parents[a.source],parents=parents,procedures=list(NAMES),
              index=fingerprint(path),eos=sorted(e.eos),cap=32,backend='default_sdpa',preview=192)
    a.out.mkdir(exist_ok=True)
    file=a.out/'spec.json'
    if file.exists():assert read(file)==spec
    else:save_json(file,spec)
    print('config',fingerprint(file),'questions',n,flush=True)
    torch.cuda.reset_peak_memory_stats(e.device)
    start=time.perf_counter()
    seen=done=0
    for i,material in inputs(cohort,False):
        meta=cohort[i]
        count=len(subset([meta]))
        dest=a.out/f'{i:04d}.json'
        refs={key:fingerprint(Path(key)/dest.name) for key in keys}
        seen+=count
        if dest.exists():
            rec=read(dest)
            assert rec['key']==meta['key'] and rec['parents']==refs
            continue
        prev,route,init=[read(Path(key)/dest.name) for key in keys]
        assert prev['parent']==refs[keys[1]] and route['parent']==refs[keys[2]]
        assert prev['key']==route['key']==init['key']==meta['key']
        tic=time.perf_counter()
        galleries=[]
        for j,((images,requests),g,p,q) in enumerate(zip(material,init['galleries'],route['galleries'],prev['galleries'],strict=True)):
            state=dict(block=i,gallery=j)
            try:
                out=responses(e,images,requests,g['metadata'],p,q,a.smoke,state)
            except Exception as err:
                state.update(exception=type(err).__name__)
                save_json(a.out.parent/f'{a.out.name}-{i:04d}-{j}-{time.time_ns()}-failure.json',state)
                raise
            galleries.append(out)
        save_json(dest,dict(key=meta['key'],parents=refs,galleries=galleries,seconds=time.perf_counter()-tic))
        done+=count
        secs=time.perf_counter()-start
        print(json.dumps(dict(block=i+1,total=len(cohort),questions=seen,seconds=round(secs,2),
              remaining=round(secs/done*(n-seen)),peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    assert seen==n
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
