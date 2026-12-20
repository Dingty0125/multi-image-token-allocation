"""Four independently encoded prompts sharing one or two images. Physical pruning at fixed positions."""
import re,torch
from bundle_design import prompts,proof,COMBOS
from vtc.data import grid_image
from vtc.engine import dense

def parse_one(statement):
    # Standalone, no access to the experimental condition, comparison prompts or outcomes.
    a=re.findall(r'(?m)^Question (A|B|red|blue)(?: \(chart [12]\))?: ',statement)
    b=re.findall(r'Answer (?:only )?question (A|B|red|blue)\b',statement.splitlines()[-1])
    assert len(a)==2 and len(set(a))==2 and len(b)==1
    return a.index(b[0])

def user_template(eng,p,panels):
    content=[{'type':'image'} for j in range(panels)]+[{'type':'text','text':p}]
    return eng.proc.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)

class Bundle:
    def __init__(self,eng,qpair,panels,fmt,smoke):
        self.eng=eng
        self.items=qpair
        self.panels=panels
        self.format=fmt
        self.device=eng.device
        assert (qpair[0].group!=qpair[1].group)==(panels==2)
        imgs=[grid_image(q.image()) for q in qpair[:panels]]
        self.grids=[eng.encode(eng.pixels(img)) for img in imgs]
        self.h,self.w=self.grids[0].shape
        assert all(g.shape==(self.h,self.w) for g in self.grids)
        self.n=self.h*self.w
        self.N=self.n*panels
        self.strings=prompts(qpair,panels,fmt)
        tok=lambda t:eng.tokenizer(t,add_special_tokens=False).input_ids
        self.ids=[tok(p) for p in self.strings]
        self.proof=proof(self.ids,fmt)
        self.route=[parse_one(p) for p in self.strings]
        assert self.route==self.proof['resolved']==[0,1,1,0]
        tmps=[user_template(eng,p,panels) for p in self.strings]
        full_ids=[];bounds=[]
        for t,p,ids in zip(tmps,self.strings,self.ids,strict=True):
            assert t.count(p)==1
            left,right=t.split(p)
            l,r=tok(left),tok(right)
            assert l+ids+r==tok(t) and l.count(eng.image_id)==panels and eng.image_id not in ids+r
            orig=l+ids+r
            full_ids.append([y for x in orig for y in ([x]*self.n if x==eng.image_id else [x])])
            i=len(l)+(self.n-1)*panels
            bounds.append((i,i+len(ids)))
        assert len(set(bounds))==1
        self.l,self.r=bounds[0]
        self.index=torch.tensor(full_ids,device=eng.device,dtype=torch.long)
        # Original dense M-RoPE positions from the model for the intact visual/text sequence.
        grid_sizes=[[1,2*self.h,2*self.w]]*panels
        self.grid_thw=torch.tensor(grid_sizes*4,device=self.device)
        self.pos,_=eng.net.model.get_rope_index(input_ids=self.index,image_grid_thw=self.grid_thw,
                                              attention_mask=torch.ones_like(self.index))
        assert self.pos.ndim==3 and self.pos.shape[:2]==(3,4)
        assert torch.equal(self.pos,self.pos[:,:1].expand_as(self.pos))
        self.vi=(self.index[0]==eng.image_id).nonzero().flatten()
        assert self.vi.numel()==self.N and self.vi[-1]<self.l
        self.non=(self.index[0]!=eng.image_id).nonzero().flatten()
        assert torch.equal(self.index[:,self.vi],torch.full((4,self.N),eng.image_id,device=self.device))
        self.x=eng.net.get_input_embeddings()(self.index)
        self.values=torch.cat([g.features.flatten(0,1) for g in self.grids],0)
        self.x[:,self.vi,:]=self.values[None]
        self.smoke_checks={}
        if panels==1:
            a,b=eng.pack(eng.text(self.strings[0]),[dense(self.grids[0])])
            assert torch.equal(a,self.x[:1]) and torch.equal(b,self.pos[:,:1])
        if smoke:
            # Validate actual processor IDs and model-generated positions for both sequential images.
            batch=eng.proc(text=[tmps[0]],images=imgs,do_resize=False,return_tensors='pt')
            assert batch.input_ids.tolist()==full_ids[:1] and batch.image_grid_thw.tolist()==grid_sizes
            assert batch.attention_mask.min()==1
            b=eng.net.model.get_rope_index(input_ids=batch.input_ids.to(self.device),
                image_grid_thw=batch.image_grid_thw.to(self.device),attention_mask=batch.attention_mask.to(self.device))[0]
            assert torch.equal(b,self.pos[:,:1])
            self.smoke_checks.update(official_ids=True,official_positions=True)
            # Sanity-check the frozen model's complete dense answer using its own multimodal packing.
            args={k:v.to(self.device) for k,v in batch.items()}
            out=eng.net(**args,logits_to_keep=1,use_cache=True,return_dict=True)
            a=eng.net(inputs_embeds=self.x[:1],position_ids=self.pos[:,:1],logits_to_keep=1,
                      use_cache=True,return_dict=True)
            u=out.logits[:,-1].float();v=a.logits[:,-1].float()
            self.smoke_checks.update(top1_agrees=bool(u.argmax()==v.argmax()),max_abs=float((u-v).abs().max()),
                            logit_cosine=float(torch.nn.functional.cosine_similarity(u,v).item()))
            assert self.smoke_checks['logit_cosine']>.999
    def sparsen(self,choices):
        # Dimension order is selector, prompt, token. Keep every non-image token.
        plans=torch.tensor(choices,device=self.device,dtype=torch.long)
        m,b,k=plans.shape
        assert b==4 and 0<k<=self.N and plans.min()>=0 and plans.max()<self.N
        assert (plans[:,:,1:]>plans[:,:,:-1]).all()
        selected=self.vi[plans]
        keep=torch.cat((self.non.expand(m,4,-1),selected),2).sort(-1).values.reshape(4*m,-1)
        batch=torch.arange(4,device=self.device).repeat(m)[:,None]
        emb=self.x[batch,keep]
        pos=self.pos[:,batch,keep]
        assert pos.shape==(3,len(emb),emb.shape[1])
        assert emb.shape[1]==self.x.shape[1]-self.N+k
        assert torch.equal(pos[:,:,-1],self.pos[:,:,-1].repeat(1,m))
        return emb,pos
    def repeat_full(self):
        a,b=self.sparsen([[list(range(self.N))]*4])
        assert torch.equal(a,self.x) and torch.equal(b,self.pos)


def predict(eng,packed,limit=24):
    x=eng.prefill(packed)
    logits=x[0].float().topk(2,dim=-1).values
    pred=eng.unpack(eng.decode(x,limit))
    for row,margin in zip(pred,(logits[:,0]-logits[:,1]).tolist(),strict=True):row['margin']=margin
    return pred

def language_route(b):
    # A second positive control that never receives image features, question keys or answer labels.
    eng=b.eng
    target=('chart' if b.panels==2 else 'listed question')
    ask='\nFor routing only, which '+target+' should the answer refer to? Reply with 1 for the first or 2 for the second. Reply with the digit only.'
    token=lambda t:eng.tokenizer(t,add_special_tokens=False).input_ids
    inputs=[token(user_template(eng,x+ask,0)) for x in b.strings]
    assert len(set(map(len,inputs)))==1
    idx=torch.tensor(inputs,device=eng.device)
    x=eng.net.get_input_embeddings()(idx)
    pos=torch.arange(x.shape[1],device=eng.device).expand(3,len(x),-1)
    logits,*_=eng.prefill((x,pos))
    digits=[token(c) for c in '12']
    assert all(len(p)==1 for p in digits)
    pair=logits[:,[u[0] for u in digits]].float()
    return dict(n=x.shape[1],logits=pair.tolist(),pick=pair.argmax(1).tolist())
