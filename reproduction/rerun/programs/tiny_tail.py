"""CPU structural checks on a random tiny network. Outputs are discarded, never study evidence."""
from pathlib import Path
import os,sys,torch,json
from transformers import AutoConfig,AutoProcessor,Qwen2_5_VLForConditionalGeneration
from vtc.engine import Engine
from vtc.data import MODELS,root_for
@torch.inference_mode()
def main():
    assert os.getenv('HF_HUB_OFFLINE')=='1'
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.manual_seed(261349)
    cache=Path(sys.argv[1])
    folder=root_for(cache,MODELS['3b'])
    e=Engine.__new__(Engine)
    e.proc=AutoProcessor.from_pretrained(folder,use_fast=False,local_files_only=True)
    e.tokenizer=e.proc.tokenizer
    cfg=AutoConfig.from_pretrained(folder,local_files_only=True)
    v=cfg.vision_config;t=cfg.text_config
    v.hidden_size=64;v.intermediate_size=96;v.out_hidden_size=256;v.depth=2;v.fullatt_block_indexes=[0,1];v.num_heads=4
    t.hidden_size=256;t.num_attention_heads=2;t.num_key_value_heads=1;t.num_hidden_layers=2;t.intermediate_size=256
    if hasattr(t,'head_dim'):t.head_dim=128
    if getattr(t,'layer_types',None) is not None:t.layer_types=t.layer_types[:t.num_hidden_layers]
    cfg._attn_implementation='sdpa'
    t._attn_implementation='sdpa'
    e.net=Qwen2_5_VLForConditionalGeneration(cfg).cpu().to(torch.bfloat16).eval()
    e.device=torch.device('cpu')
    e.image_id=cfg.image_token_id
    e.eos=[e.tokenizer.eos_token_id]
    from one_gallery import One
    from tail_design import supports,full,compact,MODES,WIDTHS
    from tail_reader import compact_positions,tensors,Embeddings,generate
    import tail_checks as checks
    import tail_reader as reader
    from copy import deepcopy
    from polar_design3 import layout
    # Two generated tokens only in this separate process, no real data and no checkpoint.
    reader.CAP=checks.CAP=2
    h,w=layout('cord')
    x=torch.randn(h*w*2,256,dtype=torch.bfloat16)
    qs=[One(e,x,h,w,q) for q in ('What is the total?', 'How many items appear on the left?')]
    weights=torch.rand(2,384).tolist()
    bad=[]
    def reject(label,fun):
        try:fun()
        except AssertionError:bad.append(label)
        else:raise ValueError('invalid input accepted '+label)
    def quiet(*a,**kw):pass
    for k in WIDTHS:
        plans=[supports(weights,k,d) for d in MODES]
        out=checks.measured(qs,plans,quiet)
        result=checks.development(qs[0],plans,out,True,quiet)
        assert len(out['answers'])==2
        assert len(result['controls'])==len(result['native'])==3
        assert sum(len(z['single']) for z in result['controls'])==68
        banks,ref,meta=checks.build(qs[0],plans)
        for d in MODES:
            assert meta['orientations'][d]['gather']['changed'][:2]==[[0,0],[0,0]]
            assert all(v>0 for v in meta['orientations'][d]['gather']['changed'][-1])
            assert banks[0].cut==k+18 and banks[2].cut==5*k//8+18
            # Reconstruct each column from its source by independent scalar coordinate matching.
            tag=ref.prefix[d].tolist()
            for i,t in enumerate(tensors(banks[2])):
                full_kv=tensors(banks[d])[i]
                for left in MODES:
                    for right in MODES:
                        row=t[5*d+2*left+right]
                        copy=[]
                        for ix in tag:
                            src=left if ix in qs[0].vi.tolist() else right
                            col=banks[d].prefix[src].tolist().index(ix)
                            copy.append(full_kv[src,:,col])
                        assert torch.equal(row,torch.stack(copy,dim=1))
                assert torch.equal(t[5*d+4],tensors(ref)[i][d])
            reject('crossed orientation',lambda:compact_positions(banks[d],[0,1],ref,1-d))
        b=qs[0]
        orig=plans[0]['physical']
        malformed=deepcopy(orig)
        malformed[2]['values'][0]+=384
        reject('wrong image',lambda:Embeddings(b,malformed))
        coreid=plans[0]['core']
        reject('duplicate access',lambda:generate(banks[0],Embeddings(b,orig),[[0,192,192]],[coreid+coreid[:1]]))
        reject('incorrect positions',lambda:compact_positions(banks[0],[0,3],ref,1))
        ref.p[0,0,0]+=1
        reject('changed rope',lambda:compact_positions(banks[0],[0,1],ref,0))
        ref.p[0,0,0]-=1
        ref.x[0,0,0]+=1
        reject('changed input',lambda:compact_positions(banks[0],[0,1],ref,0))
        print('structural checks passed',k,meta['exchange'],len(bad),flush=True)
    assert len(bad)==14
    print('PASS',flush=True)


if __name__=='__main__':main()
