"""Exact distribution of a single visual grant over all questions on a page pair."""
import argparse,json,os,time
from collections import Counter
from pathlib import Path
from hashlib import sha256
import torch,transformers
from vtc import data
from vtc.data import root_for,MODELS
from vtc.engine import Engine
from probe import save_json,fingerprint
from native_pairs2 import read,load_docs
from native_pairs_design import selection,subset
from mp_index import DB
from mp_run import resize
from balanced_pack import gallery
from balanced_design import distinct,names,increments


SIZES={1:18,2:30,3:37,4:21,5:18,6:24,7:11,8:6,9:9,10:2,11:5,12:1,14:1,17:1}
MODE={'3':'3b','7':'7b','s':'smol2'}


def links(a,cohort,index):
    count=len(subset(cohort))
    base='sm' if a.smoke else 'eval'
    keys=list(dict.fromkeys([a.source,'mpp'+base+'3','pw'+base+'3']))
    parents={k:fingerprint(Path(k)/'spec.json') for k in keys}
    files={}
    versions=dict(torch=torch.__version__,transformers=transformers.__version__,
                  cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    revisions=dict(data.REVISIONS)
    for key in keys:
        previous=read(Path(key)/'spec.json')
        assert previous['index']==fingerprint(index) and previous['versions']==versions
        assert previous['smoke']==a.smoke and previous['blocks']==len(cohort)
        assert previous['questions']==count and previous['model']==MODE[key[-1]]
        if key.startswith('pw'):
            assert previous['source']=='mpp'+base+'3' and previous['origin']==parents[previous['source']]
        else:
            expected=dict(data.REVISIONS)
            if key.endswith('s'):
                from smol_inputs import REPO,REV
                expected[REPO]=REV
                revisions[REPO]=REV
                assert previous['longest_edge']==768 and previous['manifest']==fingerprint('SmolVLM2.json')
            assert previous['revisions']==expected
        for name,t in previous['sources'].items():
            assert name==Path(name).name
            d=Path(data.__file__).parent if name in ('data.py','engine.py','diversity.py') else Path('.')
            assert fingerprint(d/name)==files.setdefault(name,t)==t
    for name in ('balanced_design.py','balanced_pack.py','balanced_run.py','ordinary_proof3.py'):
        assert name not in files
        files[name]=fingerprint(name)
    return dict(versions=versions,sources=files,parents=parents,revisions=revisions,origin=parents[a.source])


def requests(images,body,init,ref,pw):
    assert init['pages']==ref['pages']==list(images)
    ids=[]
    items=[]
    matched={}
    for r,x,t in zip(init['questions'],ref['questions'],pw['questions'],strict=True):
        q=r['qid']
        assert q==x['qid']==t['qid']
        text=body[q]
        h=sha256(text.encode()).hexdigest()
        assert h==r['question_sha']==x['question_sha']==t['question_sha']
        assert x['signals']['ll']==t['large']
        seen=[]
        for level,charge in [('small',192),('large',384)]:
            signal=t[level]
            assert signal['visual']==charge
            picked=int(signal['scores'][1]>signal['scores'][0])
            assert signal['rank']==[picked,1-picked]
            seen.append(picked)
        token=(text,r['user_sha'],x['user_sha'],tuple(seen))
        assert token==matched.setdefault(h,token)
        ids.append(h)
        items.append((q,text))
    return items,len(set(distinct(ids)))


@torch.inference_mode()
def main():
    if not __debug__:raise RuntimeError('assertions must be enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--source',choices=['mpp'+x+m for x in ('sm','eval') for m in MODE],required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--offset',type=int,default=0)
    a=parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    smoke=a.smoke
    assert smoke==a.source.startswith('mppsm') and a.limit==int(smoke) and a.offset==0
    index=Path('mp_data/index.json')
    info=read(index)
    assert info['dataset']==DB and all(fingerprint(k)==sha for k,sha in info['sources'].items())
    cohort=selection(info['rows'],smoke,0,a.limit)
    hist=Counter(len(set(r['qsha'] for r in g['items'])) for t in cohort for g in t['galleries'])
    assert hist==({1:1} if smoke else SIZES)
    q=sum(i*n for i,n in hist.items())
    assert (len(cohort),len(subset(cohort)),q)==((1,1,1) if smoke else (173,834,831))
    meta=links(a,cohort,index)
    mode=MODE[a.source[-1]]
    smol=mode=='smol2'
    if smol:
        from smol_engine import Smol
        e=Smol()
        e.image_id=e.net.config.image_token_id
    else:
        e=Engine(root_for(a.cache,MODELS[mode]))
    assert e.net.config.text_config._attn_implementation=='sdpa'
    extra=sorted({j for s in SIZES for j in increments(s)}) if smoke else []
    expected=sum(i*n*len(names(i,extra)) for i,n in hist.items())
    assert expected==(26 if smoke else 7671)
    spec=dict(model=mode,source=a.source,dataset='mp',split='dev' if smoke else 'eval',
              blocks=len(cohort),questions=len(subset(cohort)),unique=q,galleries=sum(hist.values()),
              actions=expected,sizes={str(k):v for k,v in hist.items()},extra=extra,
              offset=a.offset,limit=a.limit,smoke=smoke,cap=32,eos=sorted(e.eos),
              index=fingerprint(index),backend='default_sdpa',**meta)
    a.out.mkdir(exist_ok=True)
    path=a.out/'spec.json'
    if path.exists():assert read(path)==spec
    else:save_json(path,spec)
    print('config',fingerprint(path),'unique',q,'actions',expected,flush=True)
    torch.cuda.reset_peak_memory_stats(e.device)
    started=time.perf_counter()
    pages,body=load_docs(cohort)
    seen=done=0
    for i,part in enumerate(cohort):
        out=a.out/f'{i:04d}.json'
        refs={k:fingerprint(Path(k)/out.name) for k in spec['parents']}
        count=sum(n*len(names(n,extra)) for n in
                  (len(set(r['qsha'] for r in g['items'])) for g in part['galleries']))
        seen+=count
        if out.exists():
            prior=read(out)
            assert prior['key']==part['key'] and prior['parents']==refs and prior['calls']==count
            continue
        tic=time.perf_counter()
        prev={k:read(Path(k)/out.name) for k in refs}
        assert all(z['key']==part['key'] and len(z['galleries'])==len(part['galleries']) for z in prev.values())
        main_key=a.source[:-1]+'3'
        chooser='pw'+main_key[3:]
        assert prev[chooser]['parent']==refs[main_key]
        logs=[]
        for j,g in enumerate(part['galleries']):
            trace=dict(block=i,gallery=j)
            try:
                init,base,small=[prev[k]['galleries'][j] for k in (a.source,main_key,chooser)]
                ids=g['pages']
                items,n=requests(ids,body,init,base,small)
                assert [v[0] for v in items]==[r['qid'] for r in g['items']]
                imgs=[resize(pages[h]) for h in ids]
                data_row=gallery(e,imgs,items,init,smol,smoke,extra,trace)
                assert len(data_row['records'])==n
            except Exception as err:
                trace.update(exception=type(err).__name__)
                save_json(a.out.parent/f'{a.out.name}-{i:04d}-{j}-{time.time_ns()}-failure.json',trace)
                raise
            logs.append(data_row)
        assert count==sum(len(g['mask'])*len(g['records']) for g in logs)
        save_json(out,dict(key=part['key'],galleries=logs,parents=refs,calls=count,seconds=time.perf_counter()-tic))
        done+=count
        elapsed=time.perf_counter()-started
        print(json.dumps(dict(block=i+1,total=len(cohort),calls=seen,seconds=round(elapsed,2),
                remaining=round(elapsed*(expected-seen)/done),peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    assert seen==expected
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
