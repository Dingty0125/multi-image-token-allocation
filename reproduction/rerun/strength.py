"""Check all four allocation ratios and regenerate the anonymized receipt records."""
import argparse
from hashlib import sha256
import math
import os
from pathlib import Path
from .score import (amount,plan,checked,read,item,digest,inventory,score,store_grade,request,request_choice)
from .receipt_rates import references
from analysis import strength
from fraction_design import schedule
from strength_design import recipe,masks,SHARES,CAP

KEYS=('skytrain3','skytrain7')


def indexes():
    primary={}
    previous={}
    for tag in strength.LEVELS:
        k=96 if tag!='n4' else 384
        old=schedule(384,k)['lookup']['fixed' if tag=='f1' else 'native']
        cfg=recipe(k)
        for q,pair in zip(SHARES,cfg['lookup'][tag],strict=True):
            for slot,arms in enumerate(pair):
                for name,idx in arms.items():
                    key=tag+'.B' if name=='B' else f'{tag}.{name}{q}.{slot}'
                    assert primary.setdefault(key,(int(k==384),idx))==(int(k==384),idx)
                    if q==14:
                        anchor=(3*int(k==384),old[slot][name])
                        assert previous.setdefault(key,anchor)==anchor
    assert set(primary)==set(strength.columns()) and len(set(primary.values()))==75
    assert set(previous)==set(strength.overlap()) and len(set(previous.values()))==21
    return ([primary[k] for k in strength.columns()],[previous[k] for k in strength.overlap()])


def verify_token(x,eos):
    gaps=x['gaps'];tokens=x['tokens']
    assert 1<=len(tokens)==len(gaps)==x['generated']<=CAP
    assert gaps[0]==x['margin'] and min(gaps)>=0 and all(map(math.isfinite,gaps))
    assert isinstance(x['pred'],str) and all(type(z)==int and z>=0 for z in tokens)
    assert all(z not in eos for z in tokens[:-1])
    assert x['capped']==(tokens[-1] not in eos)
    if x['capped']:assert len(tokens)==CAP


def validate_level(level,previous,weights,cfg,spec):
    k=cfg['k']
    assert level['k']==previous['k']==k
    assert level['ids']==masks(weights,k)
    assert previous['ids']==[level['ids'][i] for i in (0,5,6)]
    depth,bytes_per_position={'3b':(36,36864),'7b':(28,57344)}[spec['model']]
    assert level['kv']==9*(18+k)*bytes_per_position
    assert len(level['answers'])==4
    active=[[cfg['counts'][j],k-cfg['counts'][j]] for j,_,_ in cfg['actions']]
    for new,old in zip(level['answers'],previous['answers'],strict=True):
        assert all(new[t]==old[t] for t in ('pack','key','prompt_sha','user_sha'))
        chk=new['check']
        assert chk['active']==active and chk['cut']==k+18
        assert chk['seq']==new['pack']['full_len']-768+k
        assert chk['layers']==depth and chk['verified']==2*depth
        assert len(new['outputs'])==len(active)
        assert chk['steps']==max(v['generated'] for v in new['outputs'])
        assert chk['hooks']==(depth*chk['steps'] if spec['smoke'] else 0)
        for val in new['outputs']:verify_token(val,spec['eos'])
        x=new['anchors']
        if spec['smoke']:
            assert len(x['cos'])==len(x['top'])==len(x['direct'])==9 and min(x['cos'])>.99
            assert x['reverse']['answers'][::-1]==new['outputs']
            assert x['reverse']['check']=={**chk,'active':active[::-1]}
        else:assert not x


def build(new,old,labels,slot,display,j,group,loc,anchor):
    cur=[new[i]['answers'][j]['outputs'][z] for i,z in loc]
    ref=[old[i]['answers'][j]['outputs'][z] for i,z in anchor]
    target=(j//2)^(j%2)
    label=labels[target]
    def grade(x):
        v=score('cord',x['pred'],label)
        return v['correct'],v['strict']
    def indicator(x):
        return [*grade(x),int(x['capped']),int(x['margin']==0),int(0 in x['gaps']),int(amount(x['pred']) is None)]
    bits=dict(zip(strength.FIELDS,map(list,zip(*map(indicator,cur))),strict=True))
    ix=[strength.columns().index(k) for k in strength.overlap()]
    drift={'string':[int(cur[i]['pred']!=z['pred']) for i,z in zip(ix,ref,strict=True)]}
    for h,k in enumerate(strength.METRICS):
        drift[k]=[bits[k][i]^grade(z)[h] for i,z in zip(ix,ref,strict=True)]
    return dict(group=group,display=display,prompt=j,slot=slot,annotated=target^display,
                same_total=(len({amount(z['totals'][0]) for z in labels})==1),drift=drift,**bits)


def generate(root,key):
    if key not in KEYS:raise KeyError(key)
    for task in plan([key]):checked(task,root)
    references(root)
    s=read(root/key/'spec.json')
    tasks,stats,index=inventory(root,'cord','train')
    assert stats==s['stats']==dict(selected=186,distinct=184)
    assert index==s['index'] and s['questions']==1488 and s['dataset']=='cord'
    assert tuple(s['shares'])==SHARES==strength.SHARES and s['settings']==[recipe(k) for k in [96,384]]
    assert s['backend']=='math' and s['cap']==CAP==24 and s['eos']
    parent='rktrain'+key[-1]
    detector='rktrain3'
    assert s['source']==parent and s['retriever']==detector
    assert s['parents']=={k:digest(root/k/'spec.json') for k in (parent,detector)}
    before=read(root/parent/'spec.json')
    assert before['versions']==s['versions'] and (before['sources'].items()<=s['sources'].items())
    ids={name:i for i,name in enumerate(sorted(z for z,_ in tasks))}
    assert len(ids)==len(tasks)==186
    loc,anchor=indexes()
    rows=[]
    for i,(uid,labels) in enumerate(tasks):
        new,old,det=[read(item(root,k,i)) for k in (key,parent,detector)]
        assert new['parents']=={k:digest(item(root,k,i)) for k in (parent,detector)}
        assert new['key']==old['key']==det['key']==uid
        assert new['uids']==old['uids']==det['uids']==[z['uid'] for z in labels]
        assert old['value']==new['value'] and len(new['galleries'])==2
        assert old['detector']==(None if parent==detector else new['parents'][detector])
        for f,g in enumerate(new['galleries']):
            new_levels=g['levels']
            old_levels=old['galleries'][f]['levels']
            assert len(new_levels)==2 and len(old_levels)==4
            for u,v in enumerate((0,3)):
                validate_level(new_levels[u],old_levels[v],old['weights'][::1-2*f],s['settings'][u],s)
            for j in range(4):
                prompt=request('cord',labels,*divmod(j,2))
                order=det['orders'][f]
                assert order['flip']==f
                user=sha256(str(order['prompts'][j]['user']).encode('ascii')).hexdigest()
                for level in new_levels:
                    row=level['answers'][j]
                    assert row['key']==j and row['user_sha']==user and row['prompt_sha']==sha256(prompt.encode()).hexdigest()
                d=request_choice(prompt,order['signals'])
                rows.append(build(new_levels,old_levels,labels,d,f,j,ids[uid],loc,anchor))
    rows.sort(key=lambda r:r['group'])
    return strength.validate(dict(name=key,dataset='cord',partition='train',groups=186,
            columns=strength.columns(),overlap=strength.overlap(),examples=rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    for key in args.keys:
        out=generate(args.work,key)
        dest=args.work/'graded'/'strength'/(key+'.json.gz')
        store_grade(out,dest)
        assert out==strength.read(dest)
        if args.require_identical:assert out==strength.read(strength.DATA/dest.name)
        print(key,strength.assess(out,'score')['reversal'])


if __name__=='__main__':main()
