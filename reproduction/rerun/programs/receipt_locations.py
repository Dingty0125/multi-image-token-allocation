"""Collect only the layout of the total line. Transcriptions and references are never read by the mask builder."""
from pathlib import Path
from collections import defaultdict,Counter
from hashlib import sha256
import json,io,sys,os
from cord_public import ROOT,DB,valid
from polar_design3 import inventory
import pyarrow.parquet as pq
from PIL import Image,ImageOps

def locations(cohort):
    wanted=defaultdict(dict)
    for _,rows in cohort:
        for row in rows:wanted[row['file']][row['idx']]=row['uid']
    results={}
    for path,items in wanted.items():
        assert valid(ROOT/path,DB['files'][path])
        j=0
        for batch in pq.ParquetFile(ROOT/path).iter_batches(batch_size=8,columns=['image','ground_truth'],use_threads=False):
            for obj in batch.to_pylist():
                if j in items:
                    uid=items[j]
                    raw=obj['image']['bytes'];assert sha256(raw).hexdigest()==uid
                    with Image.open(io.BytesIO(raw)) as img:
                        w,h=img.size
                        assert img.getexif().get(274,1)==1
                    lines=json.loads(obj['ground_truth'])['valid_line']
                    selected=[r for r in lines if r['category']=='total.total_price']
                    words=[u for r in selected for u in r['words']]
                    values=[u for u in words if u['is_key'] in (0,False,'0','false','False')]
                    boxes=[]
                    for u in (values or words):
                        q=u['quad']
                        boxes.append([[q['x'+str(i)],q['y'+str(i)]] for i in range(1,5)])
                    # Compute exact padded extents for this PIL version using an all-one shape.
                    mask=ImageOps.pad(Image.new('L',(w,h),1),(448,672),method=Image.Resampling.NEAREST,color=0,centering=(.5,.5))
                    extent=list(mask.getbbox())
                    assert uid not in results
                    results[uid]=dict(size=[w,h],rect=extent,lines=len(selected),words=len(words),value_words=len(values),boxes=boxes)
                j+=1
    assert len(results)==2*len(cohort)
    return results

if __name__=='__main__':
    assert os.environ['HF_HUB_OFFLINE']=='1'
    for split in ('dev','eval'):
        xs=locations(inventory('.','cord',split)[0])
        cnt=Counter()
        for r in xs.values():
            w,h=r['size']
            cnt['out_of_bounds']+=int(any(not (0<=x<=w and 0<=y<=h) for b in r['boxes'] for x,y in b))
            cnt['no_box']+=int(not r['boxes'])
            cnt['no_value']+=int(r['value_words']==0)
        print(split,len(xs),dict(cnt),'lines',dict(Counter(v['lines'] for v in xs.values())),
              'values',dict(Counter(v['value_words'] for v in xs.values())),flush=True)
