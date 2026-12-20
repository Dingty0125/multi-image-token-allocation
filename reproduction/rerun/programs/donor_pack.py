"""Fixed recipient coordinates and exact feature substitutions in a two-image prefix."""
from hashlib import sha256
import torch
from cord_pack import bits
from one_gallery import One
from retained_bank import Bank
from neighbor_reader import traced
from bundle_pack import predict
from donor_design import CAP,N,transfers,rules


class Transplant:
    """Only change existing visual vectors after the compact sequence has been assembled."""
    def __init__(self,base,layouts,candidates):
        self.base=base
        self.choices=[z['keep'] for z in layouts]
        dev=base.ids.device
        assert base.N==2*N and base.M==N
        assert candidates.shape==(4*N,base.x.shape[-1])
        assert candidates.dtype==base.x.dtype==torch.bfloat16
        assert torch.equal(candidates[:2*N],base.values)
        self.idx=torch.tensor(self.choices,device=dev)
        orig=torch.tensor([z['source'] for z in layouts],device=dev)
        assert orig.shape==self.idx.shape==(14,N)
        self.changed=diff=self.idx!=orig
        assert torch.equal(diff,orig>=2*N)
        self.features=candidates[orig]
        assert torch.equal(self.features[~diff],base.values[self.idx[~diff]])
        assert torch.equal(self.features[diff],candidates[2*N:][orig[diff]-2*N])
        assert diff.sum(1).tolist()==[0,12,12,36,36,48,48]*2
        for j in [0,7]:
            assert torch.equal(self.idx[j:j+7],self.idx[j].expand(7,-1))
            for head,added,both in [(1,3,5),(2,4,6)]:
                a,b=diff[j+head],diff[j+added]
                assert not (a&b).any() and torch.equal(a|b,diff[j+both])
                for mask,state in [(a,head),(b,added)]:
                    assert torch.equal(self.features[j+state][mask],self.features[j+both][mask])
        self.proof=None

    def __getattr__(self,key):
        return getattr(self.base,key)

    def sparse(self,choices):
        assert choices==self.choices
        x,p=self.base.sparse(choices)
        keep=self.vi[self.idx]
        locations=torch.cat([keep,self.non.expand(len(choices),-1)],1).sort(dim=1).values
        visual=self.ids[0,locations]==self.eng.image_id
        assert torch.equal(locations[visual],keep.flatten())
        assert torch.equal(x[visual],self.base.values[self.idx].flatten(0,1))
        assert torch.equal(p,self.base.pos[:,0,locations])
        z=x.clone()
        z[visual]=self.features.flatten(0,1)
        assert torch.equal(x[~visual],z[~visual])
        visible=z[visual].reshape(self.features.shape)
        assert torch.equal(visible,self.features) and torch.equal(visible[~self.changed],x[visual].reshape_as(visible)[~self.changed])
        if self.proof is None:
            self.proof=dict(changed=bits(visible[self.changed]),kept=bits(visible[~self.changed]),pos=bits(p))
        return z,p


class View:
    """Reselect complete rows from an already constructed batch for development checks."""
    def __init__(self,b,pair,rows):
        self.b=b
        x,p=pair
        self.choices=[b.choices[i] for i in rows]
        self.prepared=(x[rows].contiguous(),p[:,rows].contiguous())

    def __getattr__(self,key):
        return getattr(self.b,key)

    def sparse(self,choices):
        assert choices==self.choices
        return self.prepared


def certify(b,pair,acts):
    def independent(rows,proposals):
        q=View(b,pair,rows)
        bank=Bank(q.eng,q,q.choices)
        def run():
            y,c,z=bank.run(q,proposals,CAP,True)
            return y,c
        return traced(q.eng,run)
    mirror=independent(list(range(13,-1,-1)),[[13-i,a,c] for i,a,c in acts])
    singleton=[]
    for i,a,c in acts:
        singleton.append(independent([i],[[0,a,c]])['answers'][0])
    return dict(mirror=mirror,single=singleton)


def display(e,h,w,imgs,texts,enc,donors,ref,smoke):
    assert len(enc)==len(donors)==len(imgs)==2 and h*w==N
    table=transfers([z[1] for z in enc],[z[1] for z in donors])
    recipes=rules()
    acts=recipes['actions']
    values=torch.cat([z[0] for z in [*enc,*donors]])
    assert len(values)==4*N
    bank=None
    answers=[]
    proof=None
    for j,text in enumerate(texts):
        base=One(e,values[:2*N],h,w,text,imgs,smoke)
        before=ref[j]
        assert before['user']==base.user and all(base.checks[k]==v for k,v in before['pack'].items())
        b=Transplant(base,table,values)
        if bank is None:bank=Bank(e,b,b.choices)
        def decode(proposals):
            logits=[]
            def body():
                y,c,z=bank.run(b,proposals,CAP,smoke)
                if smoke:logits.append(z)
                return y,c
            return traced(e,body),logits
        out,logits=decode(acts)
        assert b.proof
        if proof is None:proof=dict(changed=b.proof['changed'],kept=b.proof['kept'])
        assert all(b.proof[k]==v for k,v in proof.items())
        anchors={}
        if smoke:
            reverse,z=decode(acts[::-1])
            diff=(logits[0]-z[0].flip(0)).abs().amax(dim=1)
            assert torch.isfinite(diff).all() and tuple(diff.shape)==(28,)
            ordinary=b.sparse(b.choices)
            direct=predict(e,ordinary,CAP)
            raw=e.prefill(ordinary)[0].float()
            neutral=logits[0][recipes['anchors']]
            sim=torch.nn.functional.cosine_similarity(raw,neutral)
            assert sim.min().item()>.99
            anchors=dict(reverse=reverse,reverse_max_abs=diff.tolist(),direct=direct,cos=sim.tolist(),top=(raw.argmax(-1)==neutral.argmax(-1)).tolist())
            if j==0:anchors.update(certify(b,ordinary,acts))
        user=sha256(str(base.user).encode('ascii')).hexdigest()
        answers.append(dict(prompt_sha=sha256(text.encode()).hexdigest(),user_sha=user,pack=base.checks,
                            compact_pos=b.proof['pos'],outputs=out['answers'],check=out['check'],anchors=anchors))
    return dict(layouts=table,proof=proof,kv=bank.persist,answers=answers)
