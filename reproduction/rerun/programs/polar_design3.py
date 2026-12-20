"""Frozen paired visual-reference intervention. No model outputs used for selection."""
from pathlib import Path
import unicodedata,re,hashlib,json
from collections import Counter
from menu_design import menus,READ_NAME
from cord_design import code,grade,amount,R,BASIC

def sha(b):return hashlib.sha256(b).hexdigest()
NUMBERS=dict(zip('zero one two three four five six seven eight nine ten'.split(),map(str,range(11))))
def clean(a):
    s=unicodedata.normalize('NFKC',a).casefold()
    s=re.sub(r'(?<=\d),(?=\d)','',s)
    s=re.sub(r'(?<!\d)\.|\.(?!\d)',' ',s)
    s=re.sub(r"[^\w.' ]+",' ',s)
    return ' '.join(NUMBERS.get(x,x) for x in s.split() if x not in {'a','an','the'})

def score(source,pred,row):
    if source=='cord':
        return grade(pred,row)
    label=clean(row['label']);y=clean(pred);assert label
    m=sum(y==clean(a) for a in row['answers']) if y else 0
    # For each of the ten held-out annotators, compare with the other nine.
    consensus=sum(min(3,(m-int(y==clean(a)))) for a in row['answers'])/30 if m else 0.
    return dict(correct=int(y==label),strict=int(pred.strip().casefold()==row['label'].strip().casefold()),
                consensus=consensus,count=m)

SYN={
'bicycle':'bike cycle cyclist biking cycling pedal','car':'automobile auto vehicle sedan van SUV cab taxi', 
'motorcycle':'bike motorbike motor scooter moped biker', 'airplane':'plane aircraft jet airliner airplane aeroplane',
'bus':'coach trolley minibus', 'train':'trains engine locomotive subway tram railway railroad rail trolley',
'truck':'lorry trailer vehicle pickup van semi','boat':'ship sailboat vessel watercraft ferry canoe yacht kayak',
'traffic light':'stoplight signal', 'fire hydrant':'hydrant','stop sign':'stop sign','parking meter':'meter',
'bench':'seat','bird':'duck chicken swan pigeon parrot gull seagull hen flamingo penguin goose geese',
'cat':'kitten feline kitty', 'dog':'puppy canine puppies pup','horse':'pony foal equine', 'sheep':'lamb ram',
'cow':'bull cattle calf ox herd buffalo', 'bear':'panda cub teddy', 'backpack':'bag pack rucksack knapsack',
'umbrella':'parasol', 'handbag':'purse bag luggage','tie':'necktie', 'suitcase':'bag luggage baggage case',
'frisbee':'disc disk', 'skis':'ski skier skiing', 'snowboard':'board snowboarder snowboarding',
'sports ball':'ball basketball football soccer volleyball baseball', 'baseball bat':'bat', 'baseball glove':'glove mitt',
'skateboard':'board skating skateboarder skating skateboarding skate', 'surfboard':'board surfing surfer surf',
'tennis racket':'racket racquet tennis', 'wine glass':'glass goblet', 'cup':'mug glass', 'knife':'knives',
'sandwich':'burger hamburger', 'hot dog':'hotdog sausage frankfurter', 'donut':'doughnut',
'couch':'sofa loveseat', 'chair':'seat stool', 'potted plant':'plant pot flower', 'toilet':'urinal',
'tv':'television monitor screen display','laptop':'computer notebook pc monitor', 'mouse':'mice',
'remote':'control controller', 'cell phone':'phone cellphone smartphone mobile iphone telephone', 'oven':'stove cooker',
'refrigerator':'fridge freezer','clock':'watch', 'scissors':'scissor', 'teddy bear':'teddy toy bear stuffed',
'hair drier':'dryer hairdryer', 'toothbrush':'brush', 'vase':'pot jar'
}
def terms(s):return set(re.findall('[a-z]+',s.casefold()))
def blocked(name,text):
    words=terms(name+' '+SYN.get(name,''))
    variants={v for w in words for v in (w,w+'s',w+'es',w[:-1]+'ies' if w.endswith('y') else w)}
    return not variants.isdisjoint(terms(text))
def article(name):
    special={'scissors':'a pair of scissors','skis':'skis','broccoli':'broccoli','sports ball':'a ball',
             'tv':'a television','hair drier':'a hair dryer','tie':'a necktie','remote':'a remote control'}
    return special.get(name,('an ' if name[0] in 'aeiou' else 'a ')+name)

def choose(photo,other,names,text):
    seen={v['category'] for v in other['objects']}
    ban=text+' '+' '.join(other['captions'])
    candidates=[]
    for obj in photo['objects']:
        c=obj['category'];name=names[str(c)]
        area=obj['area']/(photo['w']*photo['h'])
        if name in {'person','dining table'} or obj['crowd'] or c in seen or area<.01:continue
        if blocked(name,ban):continue
        candidates.append((area,-c,name))
    if not candidates:return None
    area,c,name=max(candidates)
    return dict(area=area,category=-c,query=name)

def photo_groups(meta,audit):
    photos=meta['photos'];names=meta['names'];qu=meta['questions']
    info=audit['photos'];assert set(photos)==set(info)
    freq=Counter(x['rgb'] for x in info.values())
    used=set();out=[];counts=Counter()
    for pair in sorted(meta['paired'],key=lambda p:code('polarity-vqa-order',*p)):
        counts['pairs']+=1
        key=code('polarity-vqa',*pair)
        idx=pair[::-1] if int(code('polarity-swap',key),16)%2 else pair
        rows=[qu[str(i)] for i in idx]
        q=rows[0]['q']
        if rows[1]['q']!=q or not q.strip() or rows[0]['image']==rows[1]['image']:continue
        ids=[str(r['image']) for r in rows]
        if any(freq[info[x]['rgb']]!=1 or info[x]['exif'] not in (0,1) for x in ids):continue
        counts['same_question']+=1
        a,b=[clean(r['label']) for r in rows]
        if not (a and b and a!=b):continue
        counts['different']+=1
        if any(sum(clean(z)==clean(r['label']) for z in r['answers'])<5 for r in rows):continue
        counts['five']+=1
        sel=[choose(photos[ids[j]],photos[ids[1-j]],names,q+' '+a+' '+b) for j in range(2)]
        if any(p is None for p in sel):continue
        counts['anchors']+=1
        if any(x in used for x in ids):continue
        used.update(ids)
        answers=[{clean(u) for u in row['answers'] if clean(u)} for row in rows]
        distinct=answers[0].isdisjoint(answers[1])
        counts['disjoint_refs']+=int(distinct)
        block=[dict(row,**p,qid=i,disjoint=distinct,uid=uid,file=photos[uid]['file'],
                    digest=info[uid]['sha']) for i,row,p,uid in zip(idx,rows,sel,ids,strict=True)]
        out.append((key,block))
    counts['selected']=len(out)
    return out,dict(counts)

def inventory(base,source,split):
    root=Path(base)
    hashes={}
    def load(key):
        b=(root/key/'index.json').read_bytes()
        hashes[key]=sha(b)
        return json.loads(b)
    if source=='photo':
        assert split in ('dev','eval')
        meta=load('photo_data')
        audit=load('photo_audit')
        assert audit['index']==hashes['photo_data'] and audit['archive']==meta['coco']['files']['val2017.zip']
        allrows,stats=photo_groups(meta,audit)
        assert len(allrows)>=32
        blocks=allrows[:16] if split=='dev' else allrows[16:]
    else:
        assert source=='cord' and split in ('dev','eval','train')
        key={'dev':'validation','eval':'test','train':'train'}[split]
        blocks=[(name,rows) for name,rows,_,_ in menus(load('cord_data'),key,2)]
        stats=dict(selected=len(blocks),distinct=sum(amount(rows[0]['totals'][0])!=amount(rows[1]['totals'][0]) for name,rows in blocks))
    assert len({v['uid'] for _,rows in blocks for v in rows})==len(blocks)*2
    return blocks,stats,hashes

def layout(source):return (24,16) if source=='cord' else (16,24)
def base(source,rows):
    if source=='cord':return 'What is the total amount? Answer with the amount only.'
    assert rows[0]['q']==rows[1]['q']
    return rows[0]['q'].strip()+'\nAnswer the question using a single word or phrase.'
def clause(source,row,neg):
    name=row['query']
    mention='"'+name+'"' if source=='cord' else article(name)
    label='receipt' if source=='cord' else 'photo'
    return f'Use the {label} '+('without' if neg else 'with')+' '+mention+'.'
def request(source,rows,m,neg):
    # The target question is invariant. Nothing about the counterpart item enters the prompt.
    end=base(source,rows)
    return clause(source,rows[m],neg)+' '+end
def presence(source,query):
    if source=='cord':return f'Does this receipt list "{query}"? Answer Yes or No.'
    return 'Does this photo contain '+article(query)+'? Answer Yes or No.'
def read(source):
    return READ_NAME if source=='cord' else 'Name one object in this photo. Reply only with its name.'
def digit(s):
    return s+'\nWhich image is requested? Count from 1 in the given order. Reply only with 1 or 2.'
def language(s):
    return s+'\nShould the requested image contain the mentioned item? Answer Yes if it should, or No if it should not.'
def verify_words(groups):
    assert len(groups)==4
    changes=[]
    for a,b in (groups[:2],groups[2:]):
        assert len(a)==len(b)
        changed=[(j,u,v) for j,(u,v) in enumerate(zip(a,b)) if u!=v]
        assert len(changed)==1
        changes.append(changed[0])
    assert changes[0]==changes[1] and changes[0][1]!=changes[0][2] and groups[0]!=groups[2]
    return list(changes[0])

def plans(w,weights,div):
    assert len(weights)==len(div)==2 and all(len(x)==R for x in weights+div)
    assert all(sorted(x)==list(range(R)) for x in div)
    local=[sorted(range(R),key=lambda i:(-row[i],i)) for row in weights]
    idset=lambda j,k:sorted(j*R+v for v in local[j][:k])
    both=lambda k:idset(0,k)+idset(1,k)
    allids=range(2*R)
    preview=[idset(j,48) for j in range(2)]
    whole=[idset(j,R) for j in range(2)]
    early=[idset(j,288) for j in range(2)]
    grid=[i for i in allids if (i//w+i%w)%2==0]
    diversity=sorted(i+j*R for j,x in enumerate(div) for i in x[:192])
    vit=sorted(sorted(allids,key=lambda v:(-weights[v//R][v%R],v))[:R])
    basic=dict(vit=vit,div=diversity,grid=grid,balanced=both(192))
    assert set(map(len,basic.values()))=={384} and 2*48+len(early[0])==R
    return dict(preview=preview,whole=whole,early=early,split=both(144),basic=basic)
def pick(pair,neg=False):
    assert len(pair)==2
    return int(pair[1]<pair[0] if neg else pair[1]>pair[0])

def parse(prompt):
    # No annotation or paired request. Return source, visible term for the detector and polarity.
    m=re.match(r'^Use the (receipt|photo) (with|without) ',prompt)
    assert m
    source='cord' if m[1]=='receipt' else 'photo'
    text=prompt[m.end():]
    if source=='cord':
        name=re.match(r'^"([^"]+)"\. ',text)[1]
    else:
        phrase=text.split('. ',1)[0]
        # Only the noun phrase is passed to the detector. Normalize the English article for the likelihood target.
        name=re.sub(r'^(?:an? |a pair of )','',phrase)
        if phrase=='a pair of scissors':name='scissors'
    return source,name,int(m[2]=='without')
def det_text(source,name):
    if source=='cord':return presence(source,name)
    return 'Does this photo contain '+article(name)+'? Answer Yes or No.'

def directive(s):
    src,name,z=parse(s)
    if src=='cord':
        body='Use the receipt '+('without' if z else 'with')+' "'+name+'".'
    else:
        body='Use the photo '+('without' if z else 'with')+' '+article(name)+'.'
    assert s.startswith(body+' ')
    return body
def quota(weights,k=288):
    assert len(weights)==2 and all(len(x)==384 for x in weights)
    assert k==288
    rank=[sorted(range(R),key=lambda i:(-row[i],i)) for row in weights]
    masks=[sorted(rank[0][:t]+[R+x for x in rank[1][:k-t]]) for t in range(0,k+1,36)]
    assert all(len(x)==len(set(x))==k for x in masks)
    return masks
