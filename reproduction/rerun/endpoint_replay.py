"""One-row versus archived shape, maintaining exactly the locked route."""
from .score import plan,checked,read,digest,inventory,request,request_choice,score,store_grade,item
from .neighbor import trace,verify_batch
from analysis import endpoint_replay as a
from fraction_design import planner,schedule
from hashlib import sha256
from collections import Counter
from pathlib import Path
import os,argparse


def pack(work,key='flips3'):
    for job in plan([key]):checked(job,work)
    spec=read(work/key/'spec.json')
    assert spec['answer_informed'] and spec['source']=='kheval3'
    assert spec['smoke']==(key=='flipsm3')
    groups=inventory(work,'photo','eval')[0]
    rows=[];meta=Counter()
    assert len(spec['cases'])==spec['blocks']
    for ix,(i,f,j) in enumerate(spec['cases']):
        rec=read(item(work,key,ix))
        parent=read(item(work,'kheval3',i))
        prior=read(item(work,'pheval3',i))
        uid,pair=groups[i]
        meta['seconds']+=rec['seconds']
        assert uid==parent['key']==prior['key']
        assert rec['case']==[i,f,j] and rec['parent']==digest(item(work,'kheval3',i))
        assert parent['parent']==digest(item(work,'pheval3',i))
        x,y=divmod(j,2)
        target=pair[x^y]
        text=request('photo',pair,x,y)
        d=request_choice(text,prior['orders'][f]['signals'])
        assert rec['slot']==d
        gallery=parent['galleries'][f]
        assert gallery['visual']==prior['value'][::1-2*f]==rec['visual']
        table={};classes={}
        def encode(z):
            trace(z,meta)
            assert bool(z['tokens'][-1] in rec['eos'])!=z['capped']
            assert not set(rec['eos']).intersection(z['tokens'][:-1])
            tok=tuple(z['tokens'])
            number,s=classes.setdefault(tok,(len(classes),z['pred']))
            assert s==z['pred']
            marks=score('photo',z['pred'],target)
            meta['ties']+=int(not min(z['gaps']))
            meta['caps']+=int(z['capped'])
            return [number,marks['correct'],marks['strict'],int(z['capped']),z['margin'],min(z['gaps']),z['generated']]
        for v,(level,old,new) in enumerate(zip(planner(prior['weights'][::1-2*f]),gallery['levels'],rec['units'],strict=True),1):
            k=level['k']
            assert k==96*v==new['k'] and level['ids']==old['ids']
            ref=old['answers'][j]
            assert ref['key']==j and rec['user']==ref['user_sha']
            assert rec['pack']==ref['pack'] and rec['prompt']==ref['prompt_sha']==sha256(text.encode()).hexdigest()
            cfg=schedule(384,k)
            assert len(new['masks'])==2
            for block,idx,keys in zip(new['masks'],[0,1+d],('BM','OC'),strict=True):
                ids=level['ids'][idx]
                assert block['ids']==ids
                primary=block['direct']
                assert primary['check']['visual']==k
                control,=primary['answers']
                direct=encode(control)
                assert len(block['suffixes'])==(2 if k==384 else 4)
                for tag in ('native','fixed') if k!=384 else ('native',):
                    row=table.setdefault(tag[0]+str(v),{})
                    for arm in keys:
                        j0=cfg['lookup'][tag][d][arm]
                        h,t,u=cfg['outputs'][j0]
                        entry=block['suffixes'][tag[0]+arm]
                        assert h==idx and entry['recipe']==[0,t,u]
                        assert t+u==(k if tag=='native' else 384)
                        assert [t,u][d]==((t+u)//2 if arm in 'BC' else 7*(t+u)//8)
                        # The checker takes physical counts. The two target
                        # amounts above can have a different total.
                        m=sum(p<384 for p in ids)
                        verify_batch(entry['read'],[ids],[[0,m,k-m]],True)
                        answer,=entry['read']['answers']
                        z=encode(answer)
                        previous=ref['outputs'][j0]
                        match=all(previous[name]==answer[name] for name in ('pred','generated','capped'))
                        old_grade=score('photo',previous['pred'],target)['correct']
                        meta['historical_drift']+=int(not match)
                        meta['grade_drift']+=int(old_grade!=z[1])
                        row[arm]=dict(now=z,old=old_grade,archived=match)
                        if arm in 'BO' and tag=='native':
                            row[arm]['direct']=direct
                            meta['direct_drift']+=int(z[0]!=direct[0])
        rows.append(dict(group=i,display=f,request=j,cells=table))
    assert meta['generations']==36*len(rows)
    obj=dict(outcome_informed=True,smoke=spec['smoke'],examples=rows)
    a.report(obj)
    return obj,meta


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    t=p.parse_args()
    os.umask(0o077)
    data,c=pack(t.work)
    store_grade(data,t.work/'graded'/'flips3.json.gz')
    print(c)
