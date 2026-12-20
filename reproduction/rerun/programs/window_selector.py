"""Use the frozen 3B generator to rank pages. A selector receives only pixels and a question."""
from hashlib import sha256
import torch
from one_gallery import One
from mp_design import H,W,PROMPT
from mp_vision import vision
from query_page import view,likelihood
from cord_pack import bits,encode
from window_design import selector,distinct,digest


def encode_pages(e,images,smoke):
    features=[vision(e,img,smoke) for img in images]
    values=torch.cat([v[0] for v in features])
    metadata=dict(visual=[bits(v[0]) for v in features],weights=[v[1].tolist() for v in features],
                  vision=[v[2] for v in features])
    assert len(values)==768*len(images)
    return values,metadata


def question_key(e,text):
    raw=text.strip()
    tokens=encode(e,raw)
    assert raw and tokens and len(tokens)<=512 and e.image_id not in tokens
    return dict(question_sha=sha256(text.encode()).hexdigest(),raw=sha256(raw.encode()).hexdigest(),
                encoded=digest(tokens),words=len(tokens))


def separate(e,images,values,bank,text,signal,trace):
    """Rebuild the prefix via the full stock processor, and normalize all logits directly."""
    assert len(images)==len(bank) and signal['aligned'] and signal['first_cos']>.999
    rows=[]
    for slot,(img,ids) in enumerate(zip(images,bank,strict=True)):
        v=values[slot*768:(slot+1)*768]
        b=One(e,v,H,W,PROMPT,[img],True)
        local=[x-slot*768 for x in ids]
        assert min(local)>=0 and max(local)<768
        rows.append(b.sparse([local]))
    x=torch.cat([r[0] for r in rows])
    p=torch.cat([r[1] for r in rows],dim=1)
    expected=e.pack(e.text(PROMPT),[view(values,v,H,W) for v in bank])
    assert torch.equal(x,expected[0]) and torch.equal(p,expected[1])
    prefix=e.template(PROMPT)
    combined=encode(e,prefix+text)
    left=encode(e,prefix)
    right=combined[len(left):]
    assert combined==left+encode(e,text) and right==encode(e,text)
    assert len(right)==signal['steps'] and x.shape[1]==signal['prefix']+len(bank[0])
    target=torch.tensor(right,dtype=torch.long,device=e.device)
    joined=torch.cat((x,e.net.get_input_embeddings()(target)[None].expand(len(bank),-1,-1)),dim=1)
    pos=torch.cat([p]+[p[:,:,-1:]+i for i in range(1,len(right)+1)],dim=2)
    z=e.net(inputs_embeds=joined,position_ids=pos,return_dict=True,use_cache=False,logits_to_keep=0)
    logits=z.logits[:,x.shape[1]-1:-1].float()
    assert logits.shape[:2]==(len(bank),len(right)) and torch.isfinite(logits).all()
    selected=logits[:,torch.arange(len(right),device=e.device),target]
    score=selected-torch.logsumexp(logits,dim=2)
    avg=score.double().mean(1)
    chosen=int(avg.argmax())
    old=torch.tensor(signal['scores'],dtype=torch.float64,device=e.device)
    delta=float((old-avg).abs().max())
    token=float((torch.tensor(signal['logp'],dtype=score.dtype,device=e.device)-score).abs().max())
    ref=dict(scores=avg.tolist(),slot=chosen,delta=delta,max_token=token,
             pos=bits(p),hidden=bits(x),length=joined.shape[1],prefix=x.shape[1])
    trace.update(reference=ref,record=signal)
    assert chosen==signal['rank'][0] and delta<.002
    return ref


def choose(e,images,queries,probes,panel,smoke,trace):
    assert len(images) in (2,3) and all(img.size==(672,896) for img in images)
    assert len(probes)==(0 if panel=='window' else 32)
    values,metadata=encode_pages(e,images,smoke)
    bank=selector(metadata['weights'])
    unique=[]
    ids=[sha256(t.encode()).hexdigest() for t in queries]
    alias=distinct(ids)
    for i,j in enumerate(alias):
        if j==len(unique):unique.append(queries[i])
        else:assert unique[j]==queries[i]
    tasks=[]
    for i,text in enumerate(unique):
        for term in (['large'] if panel=='double' else ['large','small']):
            tasks.append(('target',i,text,term))
    for i,text in enumerate(probes):tasks.append(('external',i,text,'large'))
    seen={}
    answers={kind:[] for kind in ('target','external')}
    controls={}
    for kind,i,text,term in tasks:
        trace.update(stage=kind,index=i,rate=term)
        row=answers[kind]
        if i==len(row):row.append(question_key(e,text))
        item=row[i]
        assert item['question_sha']==sha256(text.encode()).hexdigest()
        value=likelihood(e,values,bank[term],H,W,text.strip(),PROMPT,smoke)
        assert value['steps']==item['words'] and value['aligned']
        assert value['visual']==(384 if term=='large' else 192)
        assert value['rank'][0]==max(range(len(images)),key=value['scores'].__getitem__)
        selected=(item['encoded'],term)
        assert seen.setdefault(selected,value)==value
        item[term]=value
        if smoke:
            k=f'{kind}.{i}.{term}'
            trace['stage']='separate'
            controls[k]=separate(e,images,values,bank[term],text.strip(),value,trace)
    if smoke:
        for kind,i,text,term in reversed(tasks):
            trace.update(stage='reverse',group=kind,index=i,rate=term)
            z=likelihood(e,values,bank[term],H,W,text.strip(),PROMPT,True)
            assert z==answers[kind][i][term]
    return dict(metadata=metadata,bank=bank,aliases=alias,controls=controls,
                reversed=len(tasks) if smoke else 0,**answers)


def verify_double(actual,prior,original):
    assert actual['metadata']==original['metadata']
    assert actual['bank']['large']==prior['long']==original['plan']['preview']
    assert actual['bank']['small']==prior['short'] and actual['metadata']['visual']==prior['visual']
    for j,old,x in zip(actual['aliases'],prior['questions'],original['questions'],strict=True):
        y=actual['target'][j]
        assert old['question_sha']==x['question_sha']==y['question_sha']
        assert y['large']==old['large']==x['signals']['ll']
    return True


def reversed_pages(left,right):
    for term in ('weights','visual','vision'):
        assert left['metadata'][term]==right['metadata'][term][::-1]
    assert left['aliases']==right['aliases']
    for a,b in zip(left['target'],right['target'],strict=True):
        assert a['encoded']==b['encoded']
        for key in ('large','small'):
            assert a[key]['scores']==b[key]['scores'][::-1]
            assert a[key]['logp']==b[key]['logp'][::-1]
    return True
