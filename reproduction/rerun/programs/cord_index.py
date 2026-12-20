"""Read only CORD-v2 v7f011... parquet. Locally checkable minimum labels, IDs, sizes and receipt menu words."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json,re,io,os,sys
import pyarrow.parquet as pq
from PIL import Image
from cord_public import DB,ROOT,valid

def collect(q):
    if isinstance(q,dict):return [q]
    return [x for x in q if isinstance(x,dict)] if isinstance(q,list) else []

def rowmeta(row,path,idx):
    x=row['image']['bytes']
    uid=sha256(x).hexdigest()
    with Image.open(io.BytesIO(x)) as im:w,h=im.size
    a=json.loads(row['ground_truth'])['gt_parse']
    totals=[]
    for obj in collect(a.get('total')):
        label=obj.get('total_price')
        if isinstance(label,str):totals.append(label)
        elif isinstance(label,list):totals.extend(v for v in label if isinstance(v,str))
    items=[]
    for ent in collect(a.get('menu')):
        s=ent.get('nm')
        if not isinstance(s,str):continue
        s=' '.join(s.split())
        if (3<=len(s)<=48 and re.fullmatch(r"[A-Za-z0-9 ()/'&+.,_-]+",s)
                and not re.search(r'\d{4}',s) and len(re.findall('[A-Za-z]',s))>=3):
            items.append(s)
    split=Path(path).name.split('-')[0]
    return dict(file=path,idx=idx,uid=uid,hw=[h,w],split=split,totals=totals,items=items)

def receipts(need=None,only=None):
    for path,meta in DB['files'].items():
        if only and not Path(path).name.startswith(only+'-'):continue
        if need is not None and path not in need:continue
        loc=ROOT/path
        assert valid(loc,meta)
        pf=pq.ParquetFile(loc)
        j=0
        for batch in pf.iter_batches(batch_size=8,columns=['image','ground_truth'],use_threads=False):
            for row in batch.to_pylist():
                if need is None or j in need[path]:
                    yield rowmeta(row,path,j),row['image']['bytes']
                j+=1
        assert j==pf.metadata.num_rows

def main():
    os.umask(0o077)
    output=Path(sys.argv[1])
    only=sys.argv[2] if len(sys.argv)>2 else None
    assert only in (None,'validation','test','train')
    assert not output.exists() and output.is_relative_to('.') and not output.is_absolute() and len(output.parts)==1
    rows=[r for r,x in receipts(only=only)]
    sizes=Counter(r['split'] for r in rows)
    exp={'test':100,'train':800,'validation':100}
    assert sizes==(exp if only is None else {only:exp[only]})
    files=[Path(__file__),Path('cord_public.py')]
    obj=dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},dataset=DB,rows=rows)
    output.mkdir(mode=0o700)
    with (output/'index.json').open('x') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True)
    print(sizes,Counter(len(r['totals']) for r in rows),'unique',len(set(r['uid'] for r in rows)),
        'with_menu',sum(bool(r['items']) for r in rows))
if __name__=='__main__':main()
