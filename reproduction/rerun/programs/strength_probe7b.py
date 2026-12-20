"""No grade or label output. Compare four routes to the same ordinary first logits on one dev pair."""
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from pathlib import Path
import json
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from receipt_rates import load,get_inputs
from polar_design3 import inventory,layout
from polar3 import inputs
from one_gallery import One
from retained_bank import Bank
from strength_design import recipe,masks

def compare(x,y):
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    sim=torch.nn.functional.cosine_similarity(x.float(),y.float())
    return [round(z,8) for z in sim.tolist()],(x.argmax(1)!=y.argmax(1)).int().tolist()

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    e=Engine(root_for(Path(__import__('os').environ['ARIS_WORK'])/'cache/snapshots',MODELS['7b']))
    tasks=inventory('.','cord','dev')[0][:1]
    images=inputs(tasks,'cord')
    uid,pair=tasks[0]
    old=load(Path('rksm7/0000.json'))
    assert old['key']==uid
    pics=[images[r['uid']] for r in pair]
    enc,prompts,info=get_inputs(e,pics,pair,True,False)
    assert info['value']==old['value']
    h,w=layout('cord')
    for f,step in enumerate((1,-1)):
        values=torch.cat([v[0] for v in enc[::step]])
        weights=[v[1].tolist() for v in enc[::step]]
        for k in [96,384]:
            ids=masks(weights,k)
            rules=recipe(k)
            bank=None
            for j,q in prompts:
                b=One(e,values,h,w,q,pics[::step],True)
                if bank is None:bank=Bank(e,b,ids)
                a=bank.run(b,rules['actions'],1,True)[2][rules['anchors']].float()
                physical=b.sparse(ids)
                d=e.prefill(physical)[0].float()
                with sdpa_kernel(SDPBackend.MATH):
                    m=e.prefill(physical)[0].float()
                aa=bank.run(b,[rules['actions'][i] for i in rules['anchors']],1,True)[2].float()
                check={'split-direct':compare(a,d),'split-math':compare(a,m),
                       'direct-math':compare(d,m),'split-nine':compare(a,aa)}
                for i,x in enumerate(check['split-direct'][0]):
                    if x>.99:continue
                    seq=b.sparse([ids[i]])
                    ind=e.prefill(seq)[0].float()
                    with sdpa_kernel(SDPBackend.MATH):
                        ind_m=e.prefill(seq)[0].float()
                    check['bad'+str(i)]={u:compare(v,ind) for u,v in [('split',a[i:i+1]),('ordinary',d[i:i+1]),
                                                                       ('math',m[i:i+1]),('single_math',ind_m)]}
                print(json.dumps(dict(f=f,k=k,j=j,data=check)),flush=True)
            del bank
    print('DONE',flush=True)

if __name__=='__main__':main()

