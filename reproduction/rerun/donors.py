"""Reconstruct feature maps and all graded donor matches using only completed local runs."""
import argparse
from hashlib import sha256
import math,os,re
from pathlib import Path
from .score import (plan,checked,read,item,digest,inventory,amount,store_grade,request,request_choice)
from .strength import verify_token
from analysis import donors as result
from donor_design import TAG,assign,transfers,rules,STATES
from fraction_design import schedule

KEYS=('dntrain3','dntrain7')
MANIFEST='7fcac12472f4ad784e6f962270aa286ae99db8642c75439d29448ba0b2fc4ddb'


def coding(labels,predictions,normalize):
    y=[normalize(v) for v in labels]
    assert all(v not in (None,'') for v in y)
    aliases=[y.index(z) for z in y]
    def code(q):
        pred=normalize(q)
        return sum((1<<i) for i,k in enumerate(y) if k==pred)
    return aliases,list(map(code,predictions))


def record(labels,ans,old):
    current=[v['pred'] for v in ans]
    repeats=[current[v] for v in [0,1,14,15]]
    out=dict(equivalent={},drift={'text':[int(x!=y) for x,y in zip(repeats,old,strict=True)]})
    for field,norm in [('score',amount),('exact',lambda s:s.strip().casefold())]:
        out['equivalent'][field],out[field]=coding(labels,current,norm)
        out['drift'][field]=[int((norm(x)==norm(labels[0]))!=(norm(y)==norm(labels[0])))
                             for x,y in zip(repeats,old,strict=True)]
    out['tie']=[int(0 in v['gaps']) for v in ans]
    out['first']=[int(v['margin']==0) for v in ans]
    out['cap']=[int(v['capped']) for v in ans]
    out['invalid']=[int(amount(v) is None) for v in current]
    return out


def verify_answer(s,ans,prompt,watch,j):
    depth,size={'3b':(36,36864),'7b':(28,57344)}[s['model']]
    assert ans['prompt_sha']==sha256(prompt.encode()).hexdigest()
    assert ans['user_sha']==sha256(str(watch['user']).encode('ascii')).hexdigest()
    assert watch['pack'].items()<=ans['pack'].items()
    assert re.fullmatch('[a-f0-9]{64}',ans['compact_pos'])
    vals=ans['outputs']
    assert len(vals)==28
    for v in vals:verify_token(v,s['eos'])
    steps=max(v['generated'] for v in vals)
    active=[[336,48]]*14+[[48,336]]*14
    expected=dict(layers=depth,verified=2*depth,cut=402,seq=ans['pack']['full_len']-384,
                  hooks=depth*steps if s['smoke'] else 0,steps=steps,active=active)
    assert ans['check']==expected
    u=ans['anchors']
    if not s['smoke']:assert not u
    else:
        gaps=u['reverse_max_abs']
        seq=u['reverse']['answers']
        assert len(seq)==len(gaps)==28 and all(0<=x<math.inf for x in gaps)
        for y in seq:verify_token(y,s['eos'])
        steps=max(y['generated'] for y in seq)
        assert u['reverse']['check']=={**expected,'steps':steps,'hooks':depth*steps,'active':active[::-1]}
        assert len(u['direct'])==len(u['cos'])==len(u['top'])==14 and min(u['cos'])>.99
        if j==0:
            assert u['mirror']['check']['active']==active
            for k in [u['single'],u['mirror']['answers']]:
                assert len(k)==28
                for v in k:verify_token(v,s['eos'])
        else:assert 'single' not in u and 'mirror' not in u
    return 14*402*size


def generate(root,key,smoke=False):
    if key not in (('dnsm3','dnsm7') if smoke else KEYS):raise KeyError(key)
    for t in plan([key]):checked(t,root)
    s=read(root/key/'spec.json')
    assert s['smoke']==smoke and s['settings']==rules() and s['cap']==24 and s['backend']=='math'
    assert s['tag']==TAG and s['dataset']=='cord'
    assert s['eos'] and s['model']==key[-1]+'b' and list(STATES)==list(result.STATES)
    prefix='pcdev' if smoke else 'rktrain'
    src=prefix+key[-1];det=prefix+'3'
    assert s['source']==src and s['retriever']==det
    assert s['parents']=={p:digest(root/p/'spec.json') for p in (src,det)}
    for p in (src,det):
        prior=read(root/p/'spec.json')
        assert prior['sources'].items()<=s['sources'].items()
        assert s['versions'].items()<=prior['versions'].items()
    records,stats,index=inventory(root,'cord',s['split'])
    assert stats==s['stats'] and index==s['index']
    if smoke:records=records[:2]
    assert len(records)==(2 if smoke else 186)
    hashes=[[z['uid'] for z in pair] for _,pair in records]
    blocks=assign(hashes)
    assert blocks==s['pairs'] and len(blocks)==s['blocks']
    ordered=''.join('|'.join(sorted(hashes[p]))+'\n' for b in blocks for p in b)
    assert sha256(ordered.encode()).hexdigest()==s['manifest']
    if not smoke:assert s['manifest']==MANIFEST
    ids={z:j for j,z in enumerate(sorted(uid for uid,_ in records))}
    historical=schedule(384,384)['lookup']['native']
    out=[]
    for g,block in enumerate(blocks):
        d=read(item(root,key,g))
        assert d['block']==block and 0<d['seconds']<math.inf
        assert d['hashes']=={p:[digest(item(root,p,j)) for j in block] for p in (src,det)}
        assert len(d['recipients'])==2
        for v,(i,t) in zip(d['recipients'],[block,block[::-1]],strict=True):
            parent,other,preview=[read(item(root,p,j)) for p,j in [(src,i),(src,t),(det,i)]]
            uid,pair=records[i]
            assert uid==v['key']==parent['key']==preview['key']
            assert parent['uids']==preview['uids']==hashes[i] and other['uids']==hashes[t]
            assert other['key']==records[t][0]
            assert v['index']==i and v['donor_index']==t and len(v['views'])==2
            order=sorted(range(2),key=lambda z:hashes[t][z])
            assert v['donor_order']==order
            answers=[records[t][1][z]['totals'][0] for z in order]
            for f,display in enumerate(v['views']):
                assert display['layouts']==transfers(parent['weights'][::1-2*f],[other['weights'][n] for n in order])
                assert set(display['proof'])=={'changed','kept'}
                assert all(re.fullmatch('[a-f0-9]{64}',x) for x in display['proof'].values())
                if not smoke:
                    level=parent['galleries'][f]['levels'][3]
                    assert level['k']==384 and level['ids'][1:]==[display['layouts'][j]['keep'] for j in (0,7)]
                assert len(display['answers'])==4
                sel=preview['orders'][f]
                assert sel['flip']==f
                for j,row in enumerate(display['answers']):
                    text=request('cord',pair,*divmod(j,2))
                    watch=parent['orders'][f]['prompts'][j]
                    assert watch['user']==sel['prompts'][j]['user']
                    assert verify_answer(s,row,text,watch,j)==display['kv']
                    if smoke:continue
                    slot=request_choice(text,sel['signals'])
                    y=(j//2)^(j%2)
                    labels=[pair[a]['totals'][0] for a in (y,1-y)]+answers
                    orig=level['answers'][j]
                    assert orig['key']==j and orig['user_sha']==row['user_sha'] and orig['prompt_sha']==row['prompt_sha']
                    repeats=[orig['outputs'][o[a]]['pred'] for o in historical for a in 'CO']
                    fields=record(labels,row['outputs'],repeats)
                    out.append(dict(pair=ids[uid],block=g,display=f,prompt=j,slot=slot,annotated=f^y,**fields))
    if smoke:return
    assert s['questions']==len(out)==1488
    return result.validate(dict(name=key,dataset='cord',partition='train',groups=93,
                                 columns=result.COLUMNS,examples=out))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    for key in args.keys:
        out=generate(args.work,key)
        dest=args.work/'graded'/'donors'/(key+'.json.gz')
        store_grade(out,dest)
        assert out==result.read(dest)
        if args.require_identical:assert out==result.read(result.DATA/dest.name)
        print(key,result.infer(out['examples'],'score')['signs'])


if __name__=='__main__':main()
