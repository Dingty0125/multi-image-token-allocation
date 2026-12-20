"""Fresh 384-site single-page answers on preselected pages. No target or evidence information."""
import torch
from hashlib import sha256
from mp_design import H,W,cue
from mp_vision import vision
from document_measure import packed,now
from document_pdf import describe
from window_selector import question_key
from window_design import rank
from balanced_pack import execute
from one_gallery import One
from cord_pack import bits
from document_native import official


def timing(eng,v,text,mask,steps):
    assert steps in (6,9)
    clocks=[]
    for trial in range(6):
        t=now()
        b=One(eng,v,H,W,cue(text.strip()))
        ids=eng.decode(eng.prefill(b.sparse([mask])),steps,fixed=True)
        assert ids.shape==(1,steps)
        elapsed=now()-t
        if trial:clocks.append(elapsed)
    return dict(steps=steps,times=clocks)


def single(eng,v,image,raw,mask,smoke,reverse=False):
    # Only a single image, a visible question and a query-independent mask enter the decoder.
    assert v.shape[0]==768 and len(mask)==384 and mask==sorted(set(mask))
    prompt=cue(raw.strip())
    b=One(eng,v,H,W,prompt,[image],smoke)
    assert b.pages==1
    bank={'answer':mask}
    if smoke:bank['dense']=list(range(768))
    keys=list(bank)
    trace={}
    answers,shapes=execute(eng,b,keys[::-1] if reverse else keys,bank,trace)
    record=dict(answers=answers,shapes=shapes,pack=b.checks,input=bits(b.x),ids=bits(b.ids),
                user=sha256(str(b.user).encode('ascii')).hexdigest(),words=len(b.user))
    if smoke and not reverse:
        verify=official(eng,[image],prompt,False,b,answers['dense'],32)
        assert verify['top1'] and verify['cos']>.99 and verify['same'] and verify['exact_vision']
        assert verify['generated']==verify['manual']==answers['dense']['tokens']
        assert verify['official_x']==verify['manual_x']==record['input']
    else:verify={}
    return record,verify


def encode(eng,img,smoke,source):
    v,w,_=vision(eng,img,smoke)
    assert bits(v)==source['feature'] and packed(w)==source['saliency']
    mask=sorted(rank([w.tolist()],1)[0][:384])
    assert len(mask)==384 and 0<=mask[0]<mask[-1]<768
    return v,mask


def collect(eng,images,words,cells,visual,pixels,smoke,steps):
    assert len(words)==len(cells)>0
    if smoke:assert len(words)==1
    requested={}
    for i,row in enumerate(cells):
        for t in row:requested.setdefault(t,[]).append(i)
    result=[]
    control=[]
    kept=[]
    probe={}
    elapsed=dict(vision=0.,read=0.)
    ids=[question_key(eng,t) for t in words]
    start=now()
    for slot,(img,prev,pix) in enumerate(zip(images,visual,pixels,strict=True)):
        # Fully consume the rendering iterator to verify the pinned inventory.
        if slot not in requested:continue
        tic=now()
        assert describe(img)==pix and img.size==(672,896)
        v,mask=encode(eng,img,smoke,prev)
        elapsed['vision']+=now()-tic
        records=[]
        tic=now()
        for i in requested[slot]:
            rec,check=single(eng,v,img,words[i],mask,smoke)
            records.append(dict(index=i,record=rec))
            if smoke:control.append(dict(slot=slot,stock=check))
        elapsed['read']+=now()-tic
        result.append(dict(slot=slot,mask=mask,feature=bits(v),pixel=describe(img),records=records))
        if smoke:
            if slot==0:probe=timing(eng,v,words[0],mask,steps)
            kept.append((img,prev))
    assert [p['slot'] for p in result]==sorted(requested)
    if smoke:
        assert len(kept)==len(control)==len(result) and probe
        for j in reversed(range(len(kept))):
            im,prev=kept[j]
            v,mask=encode(eng,im,smoke,prev)
            assert mask==result[j]['mask']
            other,_=single(eng,v,im,words[0],mask,True,True)
            assert other==result[j]['records'][0]['record']
            control[j]['reverse']=other
    return dict(pages=result,inputs=ids,controls=control,timing=probe,elapsed=elapsed,total=now()-start)
