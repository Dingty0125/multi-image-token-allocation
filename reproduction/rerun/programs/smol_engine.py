"""Read-only, model-native single-axis RoPE and generation for public SmolVLM2."""
from pathlib import Path
from transformers import SmolVLMForConditionalGeneration
import torch
from smol_inputs import ROOT,processor,smol_load
from bundle_pack import Bundle
from vtc.engine import Engine as Original

class Smol:
    unpack=Original.unpack
    def __init__(self):
        self.proc=processor()
        self.tokenizer=self.proc.tokenizer
        self.net=SmolVLMForConditionalGeneration.from_pretrained(
            ROOT,attn_implementation='sdpa',dtype=torch.bfloat16,device_map={'':'cuda:0'},
            local_files_only=True,trust_remote_code=False).eval()
        self.device=self.net.device
        self.eos=self.net.generation_config.eos_token_id
        if isinstance(self.eos,int):self.eos=[self.eos]
        assert self.tokenizer.convert_tokens_to_ids('<end_of_utterance>') in self.eos
        assert len(self.net.model.text_model.layers)==24
    def prefill(self,packed):
        emb,pos=packed
        assert torch.equal(pos,pos[:1].expand_as(pos))
        out=self.net(inputs_embeds=emb,position_ids=pos[0],use_cache=True,return_dict=True,logits_to_keep=1)
        assert out.past_key_values.get_seq_length()==emb.shape[1]
        return out.logits[:,-1],out.past_key_values,pos[0,:,-1:]
    def decode(self,prefilled,limit=24):
        logits,cache,last=prefilled
        tokens=[]
        finished=torch.zeros(len(logits),dtype=torch.bool,device=self.device)
        for j in range(limit):
            tok=logits.argmax(-1,keepdim=True)
            tokens.append(tok)
            for eos in self.eos:finished|=tok[:,0].eq(eos)
            if finished.all().item() or j==limit-1:break
            z=self.net(input_ids=tok,past_key_values=cache,position_ids=last+j+1,use_cache=True,
                       return_dict=True,logits_to_keep=1)
            logits=z.logits[:,-1];cache=z.past_key_values
        return torch.cat(tokens,dim=1)
class Pair(Bundle):
    def __init__(self,eng,qpair,panels,fmt,smoke):
        assert panels==2 and qpair[0].group!=qpair[1].group
        self.eng,self.items,self.panels,self.format=eng,qpair,panels,fmt
        self.device=eng.device
        batch,d=smol_load(eng,qpair,panels,fmt)
        self.index=d['input_ids'].to(self.device)
        self.pos=torch.arange(self.index.shape[1],device=self.device).expand(3,4,-1)
        self.n=d['n'];self.N=panels*self.n
        self.proof,self.ids=d['proof'],d['ids']
        self.l,self.r=d['l'],d['r']
        self.strings=d['strings'];self.route=self.proof['resolved']
        self.vi=(self.index[0]==d['ident']).nonzero().flatten()
        self.non=(self.index[0]!=d['ident']).nonzero().flatten()
        assert len(self.vi)==self.N and self.vi[-1]<self.l
        self.x=eng.net.get_input_embeddings()(self.index)
        inputs={k:v.to(self.device) for k,v in batch.items()}
        feat=eng.net.get_image_features(inputs['pixel_values'],inputs['pixel_attention_mask'])
        self.values=feat.reshape(-1,feat.shape[-1])
        assert len(self.values)==self.N
        self.x[:,self.vi]=self.values
        self.smoke_checks={}
        if smoke:
            merged=eng.net.model.inputs_merger(input_ids=self.index[:1],
                   inputs_embeds=eng.net.get_input_embeddings()(self.index[:1]),image_hidden_states=feat)
            assert torch.equal(merged,self.x[:1])
            a=eng.net(**inputs,return_dict=True,use_cache=True,logits_to_keep=1).logits[:,-1].float()
            alt=eng.prefill((self.x[:1],self.pos[:,:1]))[0].float()
            cos=float(torch.nn.functional.cosine_similarity(a,alt).item())
            assert cos>.999
            self.smoke_checks.update(official_ids=True,official_positions=True,official_merge=True,
                top1_agrees=bool(a.argmax()==alt.argmax()),max_abs=float((a-alt).abs().max()),logit_cosine=cos)
