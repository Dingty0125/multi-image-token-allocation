"""Local index of COCO 2017 val metadata and public VQA 2.0 questions. No image bytes."""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
import json,os,zipfile
from coco_public import ROOT,DB,valid
from vqa_fetch import RES,name,verified
HASH={'Complementary_Pairs':('4788add4425f17d301fbdbeb42b9ad855122ffc420ad23b5184af21dc3d2e716','66d2dab90e7e905e2c9bf3448f3cd744e011fda33879e6109a04834f6e70c0bc'),
 'Questions':('e71f6c5c3e97a51d050f28243e262b28cd0c48d11a6b4632d769d30d3f93222a','f34d9c9909dea76700d361baddd63dd47b4494945097459b542d9fe840244811'),
 'Annotations':('0caae7c8d1dafd852727f5ac046bc1efca9b72026bd6ffa34fc489f3a7b3291e','0564650e712b34c246e4ad142894692bf2e45dee8e9cc6ebb2cedbe85731c4bf')}
def vqa(key):
    f,body=verified(key)
    assert (sha256((RES/name(key)).read_bytes()).hexdigest(),sha256(body).hexdigest())==HASH[key]
    return json.loads(body)
def main():
    os.umask(0o077)
    z='annotations_trainval2017.zip'
    assert valid(ROOT/z,DB['files'][z])
    with zipfile.ZipFile(ROOT/z) as f:
        meta=json.loads(f.read('annotations/instances_val2017.json'))
        cap=json.loads(f.read('annotations/captions_val2017.json'))
    images={r['id']:dict(file=r['file_name'],w=r['width'],h=r['height'],objects=[],captions=[]) for r in meta['images']}
    assert len(images)==5000
    for r in cap['annotations']:images[r['image_id']]['captions'].append(r['caption'])
    names={r['id']:r['name'] for r in meta['categories']}
    assert len(names)==80
    for r in meta['annotations']:
        row=images[r['image_id']]
        row['objects'].append(dict(category=r['category_id'],crowd=r['iscrowd'],box=r['bbox'],area=r['area']))
    del cap,meta
    raw=vqa('Questions')['questions']
    qtotal=len(raw)
    qs={r['question_id']:dict(image=r['image_id'],q=r['question']) for r in raw if r['image_id'] in images}
    del raw
    count=0
    for a in vqa('Annotations')['annotations']:
        count+=1
        if a['question_id'] not in qs:continue
        r=qs[a['question_id']]
        assert r['image']==a['image_id'] and 'answers' not in r
        r.update(kind=a['answer_type'],label=a['multiple_choice_answer'],answers=[x['answer'] for x in a['answers']])
    assert all(len(x['answers'])==10 for x in qs.values()) and count==qtotal
    raw_pairs=vqa('Complementary_Pairs')
    pairs=[list(x) for x in raw_pairs if x[0] in qs and x[1] in qs]
    print(len(qs),len(pairs),len(raw_pairs),qtotal,sum(qs[a]['q']==qs[b]['q'] for a,b in pairs),flush=True)
    print('images',len(images),'objects',sum(len(x['objects']) for x in images.values()),flush=True)
    out=Path('photo_data')
    out.mkdir(exist_ok=True)
    idx=dict(sources={k:sha256(Path(k).read_bytes()).hexdigest() for k in ('coco_public.py','photo_index.py','vqa_sources.py','vqa_fetch.py')},
        coco=DB,vqa=HASH,names=names,photos=images,questions=qs,paired=pairs,total_pairs=len(raw_pairs),total_questions=qtotal)
    with (out/'index.json').open('x') as f:json.dump(idx,f,sort_keys=True,allow_nan=False)
    print(sha256((out/'index.json').read_bytes()).hexdigest())
if __name__=='__main__':main()
