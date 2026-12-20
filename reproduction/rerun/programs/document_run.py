"""Measure question-conditioned localization on two long-document panels. No answer generation."""
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import argparse,os,json
import torch,transformers,pymupdf,PIL,pyarrow
from vtc import data
from vtc.engine import Engine
from probe import save_json,fingerprint
from document_inputs import get_inputs,key,digest,pixels
from document_measure import K,evaluate
from mp_design import PROMPT

ORDER=('external','long')
FILES=('document_inventory','document_assets','document_source','document_pdf',
       'document_inputs','document_check','document_measure','document_run')
PARENT=Path('aoweval3/spec.json')
ARCHIVE=Path('full-pixels.json')
IDENTITY=Path('full-inputs.json')
INDEX=Path('mp_data/index.json')


def read(path):
    return json.loads(path.read_bytes())


def config(smoke):
    base=read(PARENT)
    meta=read(IDENTITY)
    assert base['index']==meta['index']==fingerprint(INDEX)
    assert meta['inventory']==fingerprint(ARCHIVE)
    versions=dict(cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__,transformers=transformers.__version__)
    assert base['versions']==versions and meta['versions']==dict(
        transformers=transformers.__version__,torch=torch.__version__,
        pyarrow=pyarrow.__version__,pillow=PIL.__version__)
    assert base['revisions']==meta['revisions']==data.REVISIONS
    assert read(ARCHIVE)['versions']==dict(pymupdf=pymupdf.__version__,pillow=PIL.__version__)
    sources=base['sources'].copy()
    for k,v in sources.items():
        assert k==Path(k).name
        p=Path(data.__file__).parent if k in ('engine.py','data.py','diversity.py') else Path('.')
        assert v==fingerprint(p/k)
    for k in FILES:
        name=k+'.py'
        assert name not in sources
        sources[name]=fingerprint(name)
    for name,v in meta['source'].items():
        assert v==sources[name+'.py']
    for name,v in read(ARCHIVE)['code'].items():assert sources[name+'.py']==v
    expected={k:meta['rows'][k+('_pilot' if smoke else '')] for k in ORDER}
    maximum=max(q['length'] for k in ORDER for r in meta['rows'][k] for q in r['questions'])
    n=sum(len(z) for z in expected.values())
    assert n==(2 if smoke else 519) and K==192 and 1<=maximum<=512
    return dict(sources=sources,smoke=smoke,model='3b',split='dev' if smoke else 'eval',
                treatment='documents',
                parents={'aoweval3':fingerprint(PARENT)},revisions=data.REVISIONS,
                versions=versions,extras=meta['versions'],pymupdf=pymupdf.__version__,
                blocks=n,maximum=maximum,width=K,order=list(ORDER),index=meta['index'],
                inventory=meta['inventory'],inputs=fingerprint(IDENTITY),prefix=meta['prefix'],
                text_prefix=meta['prefix_length'],limit=0,offset=0),expected


def validate(row,k,slot,pos):
    assert row['panel']==k and pos==row['id']
    assert row['input']==slot['index'] and row['unit']==slot['unit']
    assert row['pixels']==slot['positions']
    assert len(row['queries'])==len(slot['questions'])
    for z,t in zip(row['queries'],slot['questions'],strict=True):
        key=z['visible']
        assert key['question_sha']==t['key'] and key['encoded']==t['encoded']
        assert key['words']==t['length']==z['original']['steps']


@torch.inference_mode()
def run(args):
    t0=perf_counter()
    torch.set_num_threads(2)
    assert os.environ.get('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    spec,expected=config(args.smoke)
    out=args.out
    out.mkdir(exist_ok=True)
    if (out/'spec.json').is_file():assert read(out/'spec.json')==spec
    else:save_json(out/'spec.json',spec)
    print('setup',spec['blocks'],spec['inputs'],flush=True)
    # Project to pixels and visible questions. The reader never receives the raw sources.
    groups={}
    for k in ORDER:
        groups[k]=get_inputs(k,args.root,read(INDEX)['rows'],read(ARCHIVE),args.smoke)
        assert len(groups[k])==len(expected[k])
        for item,slot in zip(groups[k],expected[k],strict=True):
            assert item[0]==slot['index'] and item[1]==slot['unit']
            assert [key(w) for w in item[3]]==[r['key'] for r in slot['questions']]
            assert len(item[2])==len(slot['positions'])
    setup=perf_counter()-t0
    print('input_seconds',round(setup,2),flush=True)
    eng=Engine(data.root_for(args.cache,data.MODELS['3b']))
    tokens=eng.tokenizer(eng.template(PROMPT),add_special_tokens=False).input_ids
    assert digest(tokens)==spec['prefix'] and len(tokens)==spec['text_prefix']+1
    assert eng.net.config.text_config._attn_implementation=='sdpa'
    torch.cuda.synchronize()
    load=perf_counter()-t0-setup
    print('model_seconds',round(load,2),flush=True)
    seen=0
    for k in ORDER:
        for item,slot in zip(groups[k],expected[k],strict=True):
            dest=out/f'{seen:04d}.json'
            if not dest.exists():
                tic=perf_counter()
                # Only the image iterator and the visible questions are inputs to the scoring function.
                z=evaluate(eng,pixels(k,args.root,item),item[3],args.smoke,spec['maximum'])
                row=dict(**z,panel=k,id=seen,input=item[0],unit=item[1],seconds=perf_counter()-tic,
                         inputs_seconds=setup,model_seconds=load)
                validate(row,k,slot,seen)
                save_json(dest,row)
            row=read(dest)
            validate(row,k,slot,seen)
            seen+=1
            seconds=perf_counter()-t0
            print(json.dumps(dict(block=seen,total=spec['blocks'],panel=k,seconds=round(seconds,2),
                                  pages=len(row['pixels']),queries=len(row['queries']),
                                  peak_MB=torch.cuda.max_memory_allocated()//(2**20))),flush=True)
    assert seen==spec['blocks']
    print('COMPLETE',round(perf_counter()-t0,2),flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--root',type=Path,default=Path('public-long'))
    parser.add_argument('--smoke',action='store_true')
    run(parser.parse_args())
