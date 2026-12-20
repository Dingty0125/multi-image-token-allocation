"""Check held-out requests, tokenization, pixel identity and the whole comparison without GPU use."""
from pathlib import Path
from time import monotonic
from hashlib import sha256
from collections import defaultdict
import os,sys,json,argparse
import pyarrow,transformers,PIL,torch
from transformers import AutoProcessor
from vtc import data
from vtc.engine import Engine
from mp_design import PROMPT
from document_inputs import key,digest,pixels,get_inputs
from document_pdf import describe
from document_inventory import save

def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


class Tokenizer:
    def __init__(self,cache):
        self.proc=AutoProcessor.from_pretrained(data.root_for(cache,data.MODELS['3b']),
                                               local_files_only=True,use_fast=False)
        self.tokenizer=self.proc.tokenizer
        self.prefix=Engine.template(self,PROMPT)
        self.token=self.encode(self.prefix)
        self.image_id=self.tokenizer.convert_tokens_to_ids('<|image_pad|>')
        assert self.token.count(self.image_id)==1 and self.image_id==151655
        self.short=set(self.tokenizer.all_special_ids)

    def encode(self,s):
        return self.tokenizer(s,add_special_tokens=False).input_ids

    def info(self,s):
        x=s.strip()
        tok=self.encode(x)
        assert tok and 0<len(tok)<=512 and not self.short.intersection(tok)
        assert self.token+tok==self.encode(self.prefix+x)
        return dict(key=key(s),length=len(tok),encoded=digest(tok))


def run(cache,out,root,inventory,idx):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_available()
    torch.set_num_threads(1)
    start=monotonic()
    tokenizer=Tokenizer(cache)
    index=read(idx)['rows'];inv=read(inventory)
    checks={}
    shared=defaultdict(set);questions=defaultdict(set)
    for panel in ('external','long'):
        for smoke in (True,False):
            name=panel+('_pilot' if smoke else '')
            items=get_inputs(panel,root,index,inv,smoke)
            table=[]
            for i,item in enumerate(items):
                num,unit,blobs,words=item
                if panel=='long':
                    pages=list(map(describe,pixels(panel,root,item)))
                else:pages=blobs
                assert len(pages)==len(blobs)
                row=[tokenizer.info(t) for t in words]
                table.append(dict(index=num,unit=unit,positions=pages,questions=row))
                for x in row:questions[x['encoded']].add((name,unit))
                for x in pages:shared[tuple(x)].add((name,unit))
                if not smoke and (i+1)%40==0:
                    print(name,i+1,len(items),round(monotonic()-start,2),flush=True)
            print(name,len(table),sum(len(r['positions']) for r in table),
                  sum(len(r['questions']) for r in table),max(v['length'] for r in table for v in r['questions']),
                  round(monotonic()-start,2),flush=True)
            checks[name]=table
    dup=[sorted(v) for (h,blank),v in shared.items() if not blank and len(v)>1]
    overlap=[sorted(v) for v in questions.values() if len(v)>1]
    print('nonblank shared pixels',len(dup),'group types',len(set(map(str,dup))),'shared input texts',len(overlap),flush=True)
    names=('document_check','document_inputs','window_design','mp_design','mp_index','mp_run','document_assets',
           'document_pdf','document_inventory','document_source')
    value=dict(rows=checks,versions=dict(transformers=transformers.__version__,torch=torch.__version__,
               pyarrow=pyarrow.__version__,pillow=PIL.__version__),index=fingerprint(idx),inventory=fingerprint(inventory),
               prefix=digest(tokenizer.token),prefix_length=len(tokenizer.token)-1,revisions=data.REVISIONS,
               source={n:fingerprint(Path(n+'.py')) for n in names})
    save(out,value)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('public-long'))
    p.add_argument('--inventory',type=Path,default=Path('full-pixels.json'))
    p.add_argument('--mp',type=Path,default=Path('mp_data/index.json'))
    a=p.parse_args()
    run(a.cache,a.out,a.root,a.inventory,a.mp)
