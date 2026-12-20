"""One natural free-length question on a frozen gallery, without a second question or a positional hint."""
import torch
from cord_pack import template_ids,user_template,bits
from bundle_pack import predict

class One:
    def __init__(self,eng,values,h,w,prompt,images=None,smoke=False):
        self.eng=eng;self.values=values
        self.h,self.w=h,w
        self.M=h*w
        self.N=N=len(values)
        assert N%self.M==0
        self.pages=n=N//self.M
        self.n=1
        self.device=dev=eng.device
        self.prompt=prompt
        if self.M==384:
            ids,self.user,self.l,self.r=template_ids(eng,prompt,n)
        else:
            full=user_template(eng,prompt,n)
            l,r=full.split(prompt)
            enc=lambda t:eng.tokenizer(t,add_special_tokens=False).input_ids
            assert enc(full)==enc(l)+enc(prompt)+enc(r) and enc(l).count(eng.image_id)==n
            self.user=enc(prompt)
            self.l=len(enc(l))+N-n;self.r=self.l+len(self.user)
            ids=[u for t in enc(full) for u in ([t]*self.M if t==eng.image_id else [t])]
        self.ids=idx=torch.tensor([ids],device=dev)
        self.vi=(idx[0]==eng.image_id).nonzero().flatten()
        self.non=(idx[0]!=eng.image_id).nonzero().flatten()
        assert len(self.vi)==N and int(self.vi[-1])<self.l
        self.x=eng.net.get_input_embeddings()(idx)
        self.x[:,self.vi]=values[None]
        g=torch.tensor([[1,h*2,w*2]]*n,device=dev)
        self.pos=eng.net.model.get_rope_index(input_ids=idx,image_grid_thw=g,attention_mask=torch.ones_like(idx))[0]
        self.checks=dict(start=int(self.vi[0]),full_len=len(ids),end=int(self.pos[0,0,-1]),
                        pos_sha=bits(self.pos),text_sha=bits(self.x[:,self.non]))
        if smoke:
            stock=eng.proc(text=[user_template(eng,prompt,n)],images=images,do_resize=False,return_tensors='pt')
            assert stock.input_ids.tolist()==[ids] and stock.image_grid_thw.tolist()==g.tolist()
            xx,po=self.sparse([list(range(N))])
            assert torch.equal(xx,self.x) and torch.equal(po,self.pos)
            self.checks['ids']=True

    def sparse(self,choices):
        ids=torch.tensor(choices,device=self.device,dtype=torch.long)
        B,K=ids.shape
        if K:assert ids.min()>=0 and ids.max()<self.N and (ids[:,1:]>ids[:,:-1]).all()
        keep=torch.cat((self.vi[ids],self.non.expand(B,-1)),1).sort(1).values
        x=self.x[0,keep]
        pos=self.pos[:,0,keep]
        assert pos.shape==(3,B,len(self.non)+K) and torch.equal(pos[:,:,-1],self.pos[:,:1,-1].expand(-1,B))
        flags=self.ids[0,keep]==self.eng.image_id
        assert torch.equal(x[flags].reshape(B,K,x.shape[-1]),self.values[ids])
        assert torch.equal(x[~flags].reshape(B,len(self.non),-1),self.x[0,self.non][None].expand(B,-1,-1))
        return x,pos

    def decode(self,choices):
        return predict(self.eng,self.sparse(choices),24)
