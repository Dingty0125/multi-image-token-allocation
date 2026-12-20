"""Create all supplier ranks before answering. Page decisions are never supplied here."""
from hashlib import sha256
import torch
from one_gallery import One
from mp_design import H,W,cue
from cord_pack import bits
from balanced_pack import execute
from window_selector import encode_pages,question_key
from window_design import digest
from window_proof import stock
from place_design import bank,priority,audit64


def query(e,b):
    """Use exactly the original user span, excluding wrapper and assistant tokens."""
    ids=b.ids[0,b.l:b.r]
    assert ids.tolist()==b.user and len(b.user)>0
    entries=b.x[0,b.l:b.r]
    assert torch.equal(entries,e.net.get_input_embeddings()(ids))
    assert entries.dtype==torch.bfloat16 and torch.isfinite(entries).all()
    return entries.float().contiguous().cpu().numpy()


def run(e,images,texts,dev,trace):
    assert len(images)==2 and len(set(texts))==len(texts)==4
    assert all(im.size==(672,896) for im in images)
    features,metadata=encode_pages(e,images,dev)
    assert features.dtype==torch.bfloat16 and features.shape[0]==1536
    visual=features.float().contiguous().cpu().numpy()
    holders=[]
    recs=[]
    scores=[]
    sets={}
    trace.update(metadata=metadata,rankings=scores,records=recs)
    for j,text in enumerate(texts):
        trace.update(stage='priority',supplier=j)
        prompt=cue(text.strip())
        b=One(e,features,H,W,prompt,images,dev)
        words=query(e,b)
        extra=question_key(e,text)
        row=dict(ids_sha=bits(b.ids),input_sha=bits(b.x),pack=b.checks,user_count=len(b.user),
                 user_sha=sha256(str(b.user).encode('ascii')).hexdigest(),span=[b.l,b.r],
                 user_emb=bits(b.x[0,b.l:b.r]),tokens=b.user,token_set=digest(sorted(set(b.user))),**extra)
        result=priority(visual,words)
        assert sets.setdefault(row['token_set'],digest(result))==digest(result)
        if dev:result['fp64']=audit64(visual,words,result)
        holders.append((b,prompt))
        scores.append(result)
        recs.append(row)
    masks=bank(metadata['weights'],scores,dev)
    trace.update(stage='masks',mask=masks)
    seen={}
    contexts={}
    for j,(b,prompt) in enumerate(holders):
        trace.update(stage='answer',recipient=j)
        outputs,shapes=execute(e,b,list(masks),masks,trace)
        controls={}
        for k,t in masks.items():
            key=(recs[j]['ids_sha'],tuple(t))
            check=(recs[j]['input_sha'],shapes[k],outputs[k])
            assert seen.setdefault(key,check)==check
        sig=(recs[j]['input_sha'],recs[j]['user_emb'],digest(scores[j]))
        assert contexts.setdefault(recs[j]['ids_sha'],sig)==sig
        recs[j].update(answers=outputs,shapes=shapes,controls=controls)
        if dev:
            trace.update(stage='stock')
            controls.update(stock(e,images,prompt,b,False,outputs['dense'],trace))
            trace.update(stage='reverse')
            reverse,reversed_shapes=execute(e,b,list(reversed(masks)),masks,trace)
            controls['reverse']=reverse
            assert shapes==reversed_shapes and reverse==outputs
    return dict(metadata=metadata,rankings=scores,mask=masks,records=recs)


def align(out,ref,dev):
    """Read the old saliency reference only after all masks and transcripts are complete."""
    assert out['metadata']==ref['metadata']
    assert len(ref['records'])==(1 if dev else 4)
    keys=['b384','ratio0','ratio1']+(['dense'] if dev else [])
    for k in keys:assert out['mask'][k]==ref['mask'][k]
    for i,source in enumerate(ref['records']):
        new=out['records'][i]
        assert all(v==new[k] for k,v in source.items() if k not in ('answers','shapes','controls'))
        assert all(new['shapes'][k]==source['shapes'][k] for k in keys)
        assert all(new['answers'][k]==source['answers'][k] for k in keys)
    return True
