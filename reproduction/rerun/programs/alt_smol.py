"""Pack a single prompt and two images with the native processor. Retain all non-image markers."""
from types import SimpleNamespace
import torch
from bundle_pack import user_template
from cord_pack import bits,encode
from one_gallery import One

class Gallery:
    def __init__(self,eng,imgs,prompt,smoke):
        self.eng=eng
        self.imgs=imgs
        self.ident=eng.tokenizer.convert_tokens_to_ids('<image>')
        assert self.ident==eng.net.config.image_token_id
        self.template=user_template(eng,prompt,2)
        ids=encode(eng,prompt)
        inputs=eng.proc(text=[self.template],images=[imgs],return_tensors='pt',padding=False)
        ix=inputs.input_ids[0].tolist()
        assert self.ident not in ids and ix.count(self.ident)==810
        assert inputs.pixel_values.shape[:2]==(1,10) and inputs.attention_mask.min()==1
        start=next(i for i in range(len(ix)) if ix[i:i+len(ids)]==ids)
        self.prefix=ix[:start]
        self.suffix=ix[start+len(ids):]
        assert len(self.prefix)==839 and self.prefix.count(self.ident)==810 and self.ident not in self.suffix
        self.vi=[j for j,v in enumerate(self.prefix) if v==self.ident]
        assert all(self.vi[i+80]-self.vi[i]==80 for i in range(0,810,81))
        self.inputs={k:v.to(eng.device) for k,v in inputs.items()}
        feat=eng.net.get_image_features(self.inputs['pixel_values'],self.inputs['pixel_attention_mask'])
        assert feat.ndim==3 and feat.shape[:2]==(10,81)
        self.values=feat.flatten(0,1)
        self.summary=dict(visual=[bits(f) for f in self.values.chunk(2)],prefix=self.prefix,suffix=self.suffix)
        if smoke:
            b=Alt(self,prompt,True)
            merged=eng.net.model.inputs_merger(input_ids=b.ids,inputs_embeds=eng.net.get_input_embeddings()(b.ids),image_hidden_states=feat)
            assert torch.equal(merged,b.x)
            a=eng.net(**self.inputs,return_dict=True,use_cache=True,logits_to_keep=1).logits[:,-1].float()
            y=eng.prefill((b.x,b.pos))[0].float()
            cos=float(torch.nn.functional.cosine_similarity(a,y).item())
            assert cos>.999
            self.summary.update(official=True,cos=cos,max_abs=float((a-y).abs().max()),top1=bool(a.argmax()==y.argmax()))

class Alt:
    sparse=One.sparse
    def __init__(self,p,prompt,smoke=False):
        eng=p.eng
        self.eng=eng;self.device=dev=eng.device
        self.values=p.values
        self.h=self.w=9;self.M=405;self.pages=2;self.N=810
        self.l=len(p.prefix)
        self.user=encode(eng,prompt)
        tail=self.user+p.suffix
        text=user_template(eng,prompt,2)
        assert encode(eng,text)[-len(tail):]==tail and p.ident not in tail
        ix=p.prefix+tail
        if smoke:
            stock=eng.proc(text=[text],images=[p.imgs],return_tensors='pt',padding=False)
            assert stock.input_ids[0].tolist()==ix
        self.ids=torch.tensor([ix],device=dev)
        self.vi=torch.tensor(p.vi,device=dev)
        self.non=(self.ids[0]!=p.ident).nonzero().flatten()
        self.x=eng.net.get_input_embeddings()(self.ids)
        self.x[:,self.vi]=p.values
        self.pos=torch.arange(len(ix),device=dev).expand(3,1,-1)
        self.checks=dict(start=p.vi[0],full_len=len(ix),end=len(ix)-1,pos_sha=bits(self.pos),text_sha=bits(self.x[:,self.non]),ids=smoke)
        if smoke:
            x,pos=self.sparse([list(range(810))])
            assert torch.equal(x,self.x) and torch.equal(pos,self.pos)
