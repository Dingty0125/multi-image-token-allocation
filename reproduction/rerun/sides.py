"""Audit both physical expansions against the four-rate inputs and recover paired outcomes."""
import argparse
from collections import Counter
from pathlib import Path
import math
import os
import re

from .score import plan,checked,read,item,digest,score,grade,store_grade
from .edges import source_questions,validate
from analysis import sides
from side_design import build,formula,contrasts
from fraction_design import schedule

KEYS=tuple('sd'+d+part+m for d in 'hcd' for part in ('sm','eval') for m in '37')

def geometry(weights,n):
    cases=build(weights)
    ranks=[]
    for i,row in enumerate(weights):
        assert len(row)==n and min(row)>=0 and all(math.isfinite(z) for z in row)
        ranks.append(sorted(range(n),key=lambda j:-row[j]))
    assert len(cases)==4 and len(ranks)==2
    for name,g in zip(sides.LEVELS,cases,strict=True):
        assert g['name']==name and len(g['actions'])==4 and len(g['ids'])==2
        sizes=[7*n//32,n//32]
        for j,k in enumerate(name):
            if k=='H':sizes[j]*=4
        assert g['physical']==sizes
        for d in (0,1):
            mask=sorted(n*j+ix for j in (0,1) for ix in ranks[j][:sizes[d^j]])
            assert g['ids'][d]==mask
            assert len(set(mask))==len(mask)==sum(sizes)
            for j,total in enumerate((n//2,7*n//8)):
                idx,m0,m1=g['actions'][2*d+j]
                assert idx==d and m0+m1==n and (m0,m1)[d]==total
    for d in (0,1):
        both,left,right,all_sites=[set(z['ids'][d]) for z in cases]
        assert both==(left&right) and all_sites==(left|right)
    return cases

def check_attention(spec,g,y,check,cap,n,reverse=False):
    depth={'3b':36,'7b':28}[spec['model']]
    k=sum(g['physical'])
    assert check['cut']==18+k and check['seq']==y['pack']['full_len']-2*n+k
    assert check['verified']==2*depth and check['layers']==depth
    assert check['hooks']==(depth*check['steps'] if spec['smoke'] else 0)
    assert check['steps']==max(v['generated'] for v in y['outputs'])<=cap
    active=[g['physical'][::1-2*d] for d in (0,0,1,1)]
    assert check['active']==(active[::-1] if reverse else active)

def join(spec,gal,orig,qs,weights,visual,prompts,c,codebook):
    n=spec['n'];cap=spec['cap'];sm=spec['smoke']
    doc=spec['dataset']=='mp'
    memory={'3b':36864,'7b':57344}[spec['model']]
    assert gal['visual']==visual==orig['visual']
    assert set(gal['eos']) and len(qs)==len(prompts)
    assert len(gal['levels'])==len(orig['levels'])==4
    for i,(x,b) in enumerate(zip(gal['levels'],geometry(weights,n),strict=True)):
        assert all(x[k]==z for k,z in b.items())
        assert x['kv']==2*memory*(18+sum(x['physical']))
        assert len(x['answers'])==len(qs)
        c['stored_kv']+=x['kv']
        if i in (0,3):assert x['ids']==orig['levels'][i]['ids'][1:3]
    result=[]
    for j,(q,prompt) in enumerate(zip(qs,prompts,strict=True)):
        key,d,y,label=q
        def mark(pred):
            if doc:
                v=grade(pred,label)
                return v['anls'],v['correct']
            v=score(spec['dataset'],pred,label)
            return v['correct'],v['strict']
        row=dict(slot=d,annotated=y,score=[],exact=[],cap=[],tie=[],old=[],old_exact=[],different=[])
        for i,g in enumerate(gal['levels']):
            ans=g['answers'][j]
            history=orig['levels'][i]['answers'][j]
            assert ans['key']==key==history['key']==prompt['key']
            for col in ('user_sha','prompt_sha','pack'):
                assert ans[col]==history[col]
                if col=='pack':
                    for k in ('start','end','text_sha','full_len','pos_sha'):
                        assert ans[col][k]==prompt[col][k]
                elif col in prompt:assert ans[col]==prompt[col]
            assert len(ans['outputs'])==4
            check_attention(spec,g,ans,ans['check'],cap,n)
            for t,a in enumerate(ans['outputs']):
                validate(a,cap,gal['eos'],c,codebook)
                main,exact=mark(a['pred'])
                row['score'].append(main)
                row['exact'].append(exact)
                row['cap'].append(int(a['capped']))
                row['tie'].append(int(min(a['gaps'])==0))
                if i in (0,3):
                    cfg=schedule(n,n//4 if i==0 else n)
                    link=cfg['lookup']['fixed'][t//2]['CO'[t%2]]
                    u=cfg['outputs'][link]
                    assert u[0]==1+t//2 and u[1:]==g['actions'][t][1:]
                    old=history['outputs'][link]
                    old_main,old_exact=mark(old['pred'])
                    row['old'].append(old_main)
                    row['old_exact'].append(old_exact)
                    row['different'].append(int(old['pred']!=a['pred']))
                    c['history']+=1
                    c['drift']+=int(old['pred']!=a['pred'])
                    c['grade_drift']+=int(old_main!=main)
                    c['length_drift']+=int(old['generated']!=a['generated'])
                    c['cap_drift']+=int(old['capped']!=a['capped'])
                    c['margin_drift']+=int(old['margin']!=a['margin'])
            if sm:
                control=ans['anchors']
                rev=control['reverse']
                assert rev['answers'][::-1]==ans['outputs']
                check_attention(spec,g,ans,rev['check'],cap,n,True)
                for a in rev['answers']:validate(a,cap,gal['eos'],c,codebook)
                raw=control['direct']
                assert len(raw)==2
                for d0,r in enumerate(raw):
                    assert isinstance(r['pred'],str) and 1<=r['generated']<=cap
                    assert not r['capped'] or r['generated']==cap
                    c['direct']+=1
                    # Only the largest biased-share mask has unit per-site multipliers.
                    if i==3:
                        c['direct_endpoint_drift']+=int(r['pred']!=ans['outputs'][2*d0+1]['pred'])
            else:assert not ans['anchors']
        result.append(row)
    return result

def generate(root,key):
    if key not in KEYS:raise KeyError(key)
    for task in plan([key]):checked(task,root)
    cfg=read(root/key/'spec.json')
    assert key[2]=={'photo':'h','cord':'c','mp':'d'}[cfg['dataset']]
    hist='k'+key[2:]
    old=read(root/hist/'spec.json')
    for k in ('n','model','smoke','dataset','source','versions','origin','blocks','questions','cap','backend','split'):
        assert cfg[k]==old[k]
    assert cfg['backend']=='math'
    assert cfg['n']==(768 if cfg['dataset']=='mp' else 384)
    assert cfg['cap']==(32 if cfg['dataset']=='mp' else 24)
    assert cfg['settings']=={t:formula(cfg['n'],t) for t in sides.LEVELS}
    assert list(sides.CONTRASTS)==contrasts()
    rows=[]
    c=Counter()
    lookup={}
    for i,uid,group,stack in source_questions(root,key,cfg):
        raw=read(item(root,key,i))
        previous=read(item(root,hist,i))
        assert raw['key']==previous['key']==uid
        assert raw['parent']==previous['parent']==digest(item(root,cfg['source'],i))
        assert raw['seconds']>0
        c['seconds']+=raw['seconds']
        for now,earlier,inputs in zip(raw['galleries'],previous['galleries'],stack,strict=True):
            rec=join(cfg,now,earlier,*inputs,c,lookup)
            rows.extend(dict(group=group,**r) for r in rec)
    assert len(rows)==cfg['questions'] and c['history']==8*len(rows)
    assert c['generations']==len(rows)*(32 if cfg['smoke'] else 16)
    assert c['direct']==(8*len(rows) if cfg['smoke'] else 0)
    rows.sort(key=lambda r:r['group'])
    obj=dict(name=key,dataset=cfg['dataset'],smoke=cfg['smoke'],groups=cfg['blocks'],
             levels=list(sides.LEVELS),mass=list(sides.MASS),examples=rows)
    return obj,c

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    opts=p.parse_args()
    os.umask(0o077)
    for key in opts.keys:
        obj,counts=generate(opts.work,key)
        f=opts.work/'graded'/'sides'/(key+'.json.gz')
        store_grade(obj,f)
        assert obj==sides.read(f)
        if opts.require_identical:assert obj==sides.read(sides.DATA/f.name)
        print(key,dict(counts))

if __name__=='__main__':main()
