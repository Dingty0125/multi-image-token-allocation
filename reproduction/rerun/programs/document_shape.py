"""Explain shape-dependent rankings on the two archived development inputs only."""
import argparse,os
from pathlib import Path
import torch
from document_run import (config,validate,read,data,Engine,get_inputs,pixels,save_json,
                          fingerprint,INDEX,ARCHIVE,ORDER,PROMPT)
from document_measure import (vision,packed,bits,describe,rank,K,H,W,likelihood,
                              digest,question_key)


def schedules(n,b):
    """Two complete covers for every row of a batch of width b."""
    assert 1<=b<=4<n
    x=[(j*2+1)%n for j in range(n)]
    assert sorted(x)==list(range(n))
    for j in range(n):
        yield [x[(j+i)%n] for i in range(b)]
    for j in range(n):
        yield [(j+(i+1)//2*(-1 if i%2 else 1))%n for i in range(b)]


def run(e,images,question,ref):
    vals=[];sal=[];seen=[];checks=[]
    for im in images:
        v,w,c=vision(e,im,True)
        vals.append(v)
        sal.append(w.tolist())
        seen.append(describe(im))
        checks.append(dict(feature=bits(v),saliency=packed(w),check=c))
    assert checks==ref['visual'] and seen==ref['pixels']
    n=len(seen)
    masks=[sorted(k[:K]) for k in rank(sal,n)]
    assert digest(masks)==ref['ids']
    features=torch.cat(vals)
    old,=ref['queries']
    assert question_key(e,question)==old['visible']
    def probe(index):
        batch=[masks[i] for i in index]
        x=likelihood(e,features,batch,H,W,question.strip(),PROMPT,False)
        assert x['aligned'] and x['steps']==old['original']['steps']
        return dict(order=index,scores=x['scores'],logp=x['logp'])
    whole=list(range(n))
    explicit=[probe(whole),probe(whole[::-1])]
    groups=[]
    for b in range(1,5):
        copies=[probe([i]*b) for i in whole]
        other=[probe(x) for x in schedules(n,b)]
        groups.append(dict(size=b,copies=copies,other=other))
        print('complete',n,b,flush=True)
    return dict(explicit=explicit,groups=groups,visual=digest(checks),ids=digest(masks),
                question=old['visible'])


@torch.inference_mode()
def main():
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--root',type=Path,default=Path('public-long'))
    a=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert not a.out.exists() and os.environ.get('HF_HUB_OFFLINE')=='1'
    assert not torch.backends.cuda.matmul.allow_tf32
    spec,layout=config(True)
    src=Path('lfsm3')
    assert read(src/'spec.json')==spec
    e=Engine(data.root_for(a.cache,data.MODELS['3b']))
    assert e.net.config.text_config._attn_implementation=='sdpa'
    rows=[]
    for i,k in enumerate(ORDER):
        item,=get_inputs(k,a.root,read(INDEX)['rows'],read(ARCHIVE),True)
        q,=item[3]
        file=src/f'{i:04d}.json'
        old=read(file)
        validate(old,k,layout[k][0],i)
        assert item[0]==old['input'] and item[1]==old['unit']
        result=run(e,pixels(k,a.root,item),q,old)
        rows.append(dict(panel=k,source=fingerprint(file),**result))
    save_json(a.out,dict(program=fingerprint('document_shape.py'),
                         parent=fingerprint(src/'spec.json'),rows=rows))
    print('COMPLETE',fingerprint(a.out),flush=True)


if __name__=='__main__':main()
