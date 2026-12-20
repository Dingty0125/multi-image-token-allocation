"""Two literal commands, two orders, two independent saliency sources with shared absolute positions."""
from polar_design3 import layout,base
from relay_design import ordinal
from crossed_design import plan,RANK,ANCHORS
from chart_vision import vision
from cord_pack import bits
from one_gallery import One
from retained_bank import Bank,run_verified
from bundle_pack import predict
import torch

def read(bank,b,p,smoke,conflict,limit=24):
    y,z,u=run_verified(bank,b,p['recipe'],limit,smoke,conflict)
    plain=b.sparse(p['ids'])
    normal=predict(b.eng,plain,limit)
    if smoke:
        native=b.eng.prefill(plain)[0].float()
        extract=[(r,j) for j,(r,m,n) in enumerate(p['recipe']) if m==sum(v<384 for v in p['ids'][r])]
        assert [r for r,j in sorted(extract)]==list(range(len(p['ids'])))
        logits=u[[j for r,j in sorted(extract)]]
        z.update(cos=torch.nn.functional.cosine_similarity(native,logits).tolist(),max_abs=(native-logits).abs().amax(1).tolist(),
                  top=(native.argmax(1)==logits.argmax(1)).tolist())
        assert min(z['cos'])>.99
    return dict(all_input_ids=bits(b.ids),user=b.user,pack=b.checks,answers=y,ordinary=normal,check=z)

def run(e,src,payload,parents,relay,model,smoke,conflict):
    imgs,items=payload
    h,w=layout(src);native=parents[model]
    enc=[vision(e,img,smoke) for img in imgs]
    values=[v[0] for v in enc]
    assert [bits(v) for v in values]==native['value']==relay['visual']
    assert [v[1].tolist() for v in enc]==native['weights']
    assert all(row['uids']==[r['uid'] for r in items] for row in list(parents.values())+[relay])
    assert relay['hints']==[ordinal(j,base(src,items)) for j in (0,1)]
    out=[]
    for flip in (0,1):
        t=1-2*flip
        p=plan({r:parents[r]['weights'][::t] for r in RANK})
        b=[One(e,torch.cat(values[::t]),h,w,q,imgs[::t],smoke) for q in relay['hints']]
        for x,y in zip(b,relay['orders'][flip]['hints'],strict=True):
            assert x.user==y['user'] and all(x.checks[f]==y['pack'][f] for f in ('pos_sha','text_sha','start','end','full_len'))
        bank=Bank(e,b[0],p['ids'])
        responses=[read(bank,k,p,smoke,conflict) for k in b]
        out.append(dict(flip=flip,plan=p,hints=responses,kv=bank.persist))
        del bank
    return dict(orders=out,visual=native['value'])
