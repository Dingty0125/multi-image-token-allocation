"""Read MP-DocVQA validation shards, preserve document identity, no raw images or questions in index."""
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
import os,json,sys,ast,re,io,argparse
from PIL import Image,ImageOps
import pyarrow.parquet as pq
from mp_public import DB,ROOT,valid

def digest_bytes(data):
    return sha256(data).hexdigest()

def fingerprint(p):
    return digest_bytes(Path(p).read_bytes())

def decode_list(s):
    assert isinstance(s,str) and len(s)<10000
    v=ast.literal_eval(s)
    assert isinstance(v,list) and 1<=len(v)<=300 and all(isinstance(x,str) and len(x)<=4000 for x in v)
    return v

def parse(raw,name,idx):
    assert raw['data_split']=='val'
    page_ids=decode_list(raw['page_ids'])
    orig=decode_list(raw['answers'])
    n=len(page_ids)
    assert 1<=n<=20
    ans_index=int(raw['answer_page_idx'])
    assert 0<=ans_index<n
    question=raw['question']
    assert isinstance(question,str) and len(question)<2048 and not any(s in question for s in ['<|','|>'])
    qid=raw['questionId']
    assert qid.isdigit() and len(qid)<16
    doc=digest_bytes(raw['doc_id'].encode())
    fields=[raw['image_'+str(j+1)] for j in range(20)]
    blobs=[(x or {}).get('bytes') for x in fields]
    assert all(blobs[:n]) and not any(blobs[n:])
    signatures=[digest_bytes(x) for x in blobs[:n]]
    ids=[digest_bytes(x.encode()) for x in page_ids]
    result=dict(file=name,index=idx,qid=qid,doc=doc,pages=signatures,page_ids=ids,n=n,
        qsha=digest_bytes(question.encode()),qlen=len(question),page=ans_index,labels=orig)
    return result,question,blobs[:n]

def iterate(need=None,shards=0,verified=True):
    paths=list(DB['files'])
    if shards:paths=paths[:shards]
    for name in paths:
        if need is not None and name not in need:continue
        loc=ROOT/name
        if verified:assert valid(loc,DB['files'][name]),name
        pf=pq.ParquetFile(loc);i=0
        for batch in pf.iter_batches(batch_size=6,use_threads=False):
            if need is None or any(j in need[name] for j in range(i,i+len(batch))):
                for j,raw in enumerate(batch.to_pylist(),i):
                    if need is None or j in need[name]:yield parse(raw,name,j)
            i+=len(batch)
        assert i==pf.metadata.num_rows

def stats(rows):
    docs=defaultdict(set);pageids=defaultdict(set);shares=defaultdict(set)
    for r in rows:
        docs[r['doc']].add(tuple(r['pages']))
        for pid,x in zip(r['page_ids'],r['pages'],strict=True):
            pageids[pid].add(x);shares[x].add(r['doc'])
    return dict(queries=len(rows),ids=len(set(x['qid'] for x in rows)),documents=len(docs),pages=len(pageids),
                images=len(shares),across=sum(len(s)>1 for s in shares.values()),page_variants=sum(len(v)>1 for v in pageids.values()),
                sequences=sum(map(len,docs.values())),multiple=sum(len(z)>1 for z in docs.values()),
                repeating=sum(len(set(r['pages']))<r['n'] for r in rows),no_response=sum(not any(x.strip() for x in r['labels']) for r in rows),
                blank_question=sum(r['qlen']==0 for r in rows),lengths=dict(sorted(Counter(r['n'] for r in rows).items())))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--shards',type=int,default=0)
    a=p.parse_args()
    assert 0<=a.shards<=29
    os.umask(0o077)
    rows=[];seen=set();sizes=[]
    for rec,q,imgs in iterate(shards=a.shards):
        for raw,y in zip(imgs,rec['pages']):
            if y in seen:continue
            with Image.open(io.BytesIO(raw)) as im:
                sizes.append(im.size)
            seen.add(y)
        rows.append(rec)
        if len(rows)%500==0:print('verified',len(rows),flush=True)
    info=stats(rows)
    print(info,flush=True)
    print('min/max width and height',[(min(x),max(x)) for x in zip(*sizes)],flush=True)
    if a.shards:return
    assert len(DB['files'])==29 and info['queries']==5187 and info['ids']==5187
    obj=dict(dataset=DB,rows=rows,summary=info,sources={k:fingerprint(k) for k in ['mp_public.py',Path(__file__).name]})
    body=(json.dumps(obj,separators=(',',':'))+'\n').encode()
    base=Path('mp_data')
    base.mkdir(exist_ok=True)
    archive=base/'index.json'
    if archive.exists():assert archive.read_bytes()==body
    else:
        with archive.open('xb') as f:f.write(body)
    print('COMPLETE',len(body),fingerprint(archive))
if __name__=='__main__': main()
