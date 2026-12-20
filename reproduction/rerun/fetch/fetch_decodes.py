"""Check every recorded response against its actual generated IDs on CPU, after a complete capture."""
import argparse,json,os
from pathlib import Path
from collections import Counter
import torch
from document_check import Tokenizer
from window_design import digest
from fetch_design import EOS,TOTAL
from probe import fingerprint


def enumerate_answers(x):
    if isinstance(x,list):
        for t in x:yield from enumerate_answers(t)
    elif isinstance(x,dict):
        if 'tokens' in x:
            yield x
        else:
            for t in x.values():yield from enumerate_answers(t)


def verify(root,decode,mode):
    files=[]
    counts=Counter()
    for i in range(TOTAL[mode][0]):
        path=root/f'{i:04d}.json'
        files.append(fingerprint(path))
        data=json.loads(path.read_bytes())
        assert data['id']==i
        n=0
        for row in enumerate_answers(data):
            ids=row['tokens']
            assert 1<=len(ids)==row['generated']<=32 and set(ids[:-1]).isdisjoint(EOS)
            assert (ids[-1] not in EOS)==row['capped']
            if row['capped']:assert len(ids)==32
            raw=decode(ids if row['capped'] else ids[:-1],skip_special_tokens=True)
            assert raw.strip()==row['pred']
            n+=1
            counts.update(calls=1,tokens=len(ids),stops=int(ids[-1] in EOS))
        # Repeated warmups and separate check files are byte/structure-verified offline.
        assert n==(226 if mode=='dev' else 21*len(data['inputs']))
    return dict(files=digest(files),counts=counts)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('HF_HUB_OFFLINE')=='1'
    assert not torch.cuda.is_available()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True,type=Path)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--mode',choices=TOTAL,required=True)
    a=p.parse_args()
    e=Tokenizer(a.cache)
    print(json.dumps(dict(decodes=verify(a.run,e.tokenizer.decode,a.mode))),flush=True)
