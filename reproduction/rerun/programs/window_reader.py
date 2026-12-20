"""Fresh decoder inputs for the two display orders and the original three-page requests."""
from hashlib import sha256
import torch
from mp_design import H,W,cue
from one_gallery import One
from balanced_pack import execute
from bundle_pack import user_template
from cord_pack import bits,encode
from window_design import distinct,plans,digest
from window_selector import encode_pages,question_key
from window_proof import stock


class Tiled:
    """Process the whole display with the native five-tile layout on every page."""
    def __init__(self,e,images,prompt,smoke):
        self.e=e
        self.images=images
        self.m=m=len(images)
        self.count=405*m
        def inputs(p):
            return e.proc(text=[user_template(e,p,m)],images=[images],padding=False,return_tensors='pt')
        self.inputs=inputs
        packed=inputs(prompt)
        assert packed.pixel_values.shape[:2]==(1,5*m) and packed.attention_mask.min()==1
        tokens=packed.input_ids[0].tolist()
        user=encode(e,prompt)
        candidates=[j for j in range(len(tokens)) if tokens[j:j+len(user)]==user]
        at,=candidates
        self.prefix=tokens[:at]
        self.suffix=tokens[at+len(user):]
        assert self.prefix.count(e.image_id)==self.count and e.image_id not in user+self.suffix
        raw={k:v.to(e.device) for k,v in packed.items()}
        hidden=e.net.get_image_features(raw['pixel_values'],raw['pixel_attention_mask'])
        assert hidden.ndim==3 and hidden.shape[:2]==(m*5,81)
        self.values=hidden.flatten(0,1)
        self.metadata=dict(visual=[bits(v) for v in self.values.split(405)],prefix=self.prefix,suffix=self.suffix,
                           token=int(e.image_id),tiles=5*m)
        if smoke:
            check=TiledOne(self,prompt,True)
            merged=e.net.model.inputs_merger(input_ids=check.ids,
                     inputs_embeds=e.net.get_input_embeddings()(check.ids),image_hidden_states=hidden)
            assert torch.equal(merged,check.x)


class TiledOne:
    sparse=One.sparse
    def __init__(self,base,prompt,smoke):
        e=self.eng=base.e
        self.device=dev=e.device
        self.N=base.count
        self.values=base.values
        self.l=len(base.prefix)
        self.user=encode(e,prompt)
        suffix=self.user+base.suffix
        assert encode(e,user_template(e,prompt,base.m))[-len(suffix):]==suffix
        assert e.image_id not in suffix
        complete=base.prefix+suffix
        if smoke:assert base.inputs(prompt).input_ids[0].tolist()==complete
        self.ids=torch.tensor([complete],device=dev)
        self.non=torch.where(self.ids[0]!=e.image_id)[0]
        self.vi=torch.where(self.ids[0]==e.image_id)[0]
        assert len(self.vi)==self.N and self.vi[-1]<self.l
        tiles=self.vi.view(-1,81)
        assert torch.all(tiles[:,80]-tiles[:,0]==80)
        self.x=e.net.get_input_embeddings()(self.ids)
        self.x[:,self.vi]=self.values
        self.pos=torch.arange(len(complete),device=dev).expand(3,1,-1)
        self.checks=dict(start=int(self.vi[0]),end=len(complete)-1,full_len=len(complete),
                         text_sha=bits(self.x[:,self.non]),pos_sha=bits(self.pos),ids=smoke)
        if smoke:
            x,pos=self.sparse([list(range(self.N))])
            assert torch.equal(x,self.x) and torch.equal(pos,self.pos)


def read_display(e,images,queries,panel,smol,smoke,trace):
    assert panel in ('window','triple') and len(images)==(3 if panel=='triple' else 2)
    assert queries and all(t.strip() for t in queries) and all(im.size==(672,896) for im in images)
    aliases=distinct([sha256(text.encode()).hexdigest() for text in queries])
    n=len(set(aliases))
    if smol:
        t=Tiled(e,images,cue(queries[0]),smoke)
        metadata=t.metadata
        build=lambda prompt:TiledOne(t,prompt,smoke)
        weights=None
    else:
        values,metadata=encode_pages(e,images,smoke)
        weights=metadata['weights']
        build=lambda prompt:One(e,values,H,W,prompt,images,smoke)
    actions=plans(panel,n,smoke,weights)
    saved=[]
    matches={}
    contexts={}
    prefixes={}
    for i,(code,text) in enumerate(zip(aliases,queries,strict=True)):
        trace.update(stage='pack',request=i)
        prompt=cue(text.strip())
        b=build(prompt)
        key=question_key(e,text)
        info=dict(ids_sha=bits(b.ids),input_sha=bits(b.x),user_sha=sha256(str(b.user).encode('ascii')).hexdigest(),
                  user_count=len(b.user),pack=b.checks,**key)
        if code in matches:
            assert matches[code]==(text,info)
            continue
        assert code==len(saved)
        matches[code]=(text,info)
        trace['stage']='read'
        answers,shapes=execute(e,b,list(actions),actions,trace)
        controls={}
        if smoke:
            trace.update(stage='stock')
            controls=stock(e,images,prompt,b,smol,answers['dense'],trace)
            trace['stage']='reverse'
            reverse,check=execute(e,b,list(reversed(actions)),actions,trace)
            trace.update(forward=answers,reverse=reverse)
            assert reverse==answers and check==shapes
            controls['reverse']=reverse
        for k,v in shapes.items():
            assert prefixes.setdefault(k,v['prefix'])==v['prefix']
        signal=(info['input_sha'],digest(answers),digest(shapes))
        assert contexts.setdefault(info['ids_sha'],signal)==signal
        saved.append(dict(**info,controls=controls,answers=answers,shapes=shapes))
    assert len(saved)==n
    return dict(metadata=metadata,aliases=aliases,mask=actions,records=saved)


def legacy(display,original,smol):
    """Only the earlier two-page development input, in the original display order."""
    x=display['records'][0]
    ref=original['questions'][0]
    assert x['question_sha']==ref['question_sha'] and x['user_sha']==ref['user_sha']
    assert x['pack']==ref['pack'] and x['user_count']==ref['words']
    assert ref['dense'].items()<=x['answers']['dense'].items()
    metadata=display['metadata']
    if smol:
        assert all(metadata[k]==original['metadata']['vision'][k] for k in ('visual','prefix','suffix'))
    else:assert metadata==original['metadata']
    return True


def linked(reader,selector,model):
    assert reader['aliases']==selector['aliases']
    if model=='3b':assert reader['metadata']==selector['metadata']
    for r,t in zip(reader['records'],selector['target'],strict=True):
        assert (r['question_sha'],r['raw'])==(t['question_sha'],t['raw'])
        if model!='smol2':assert r['encoded']==t['encoded'] and r['words']==t['words']
    return True
