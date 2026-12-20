"""Check 576-site emissions, their two conventions, and ordered mask provenance."""
from collections import Counter
from pathlib import Path
import argparse, math, os

from . import same_pages, execution, preview
from .score import read, item, digest, selection, store_grade, masks
from .reserved import scores
from fraction_design import schedule, planner
from analysis import bundle_inputs as b


def verify_inputs(work,root,check):
    pages=b.a.read(root)
    assert same_pages.generate(work,root,check)==pages
    d,grades,_=preview.generate(work,'pweval3')
    parents=b.parents(root)
    assert parents['preview/pweval3.json.gz']==b.SEAL.digest(d)
    for m in '37':
        assert parents['limits/kdeval'+m+'.json.gz']==b.SEAL.digest(grades[m])
    fresh,_=execution.generate(work,'paeval3')
    assert parents['execution/paeval3.json.gz']==b.SEAL.digest(fresh)
    return pages,parents


def scan(work,pages):
    index=work/'mp_data/index.json'
    parts=selection(read(index)['rows'],False,0,0)
    assert len(parts)==173
    rule=schedule(768,576)
    j=rule['lookup']['native'][0]['B']
    assert j==rule['lookup']['native'][1]['B'] and rule['outputs'][j]==[0,288,288]
    for m in '37':
        spec=read(work/('kdeval'+m)/'spec.json')
        assert spec['settings'][2]==rule and spec['source']=='mppeval'+m
    count=0
    for group,(ix,unit) in enumerate(sorted(enumerate(parts),key=lambda kv:kv[1]['key'])):
        jobs=['mppeval3','mppeval7','mppevals','kdeval3','kdeval7','paeval3']
        blocks={k:read(item(work,k,ix)) for k in jobs}
        assert all(val['key']==unit['key'] for val in blocks.values())
        for m in '37':assert blocks['kdeval'+m]['parent']==digest(item(work,'mppeval'+m,ix))
        for s,gal in enumerate(unit['galleries']):
            v={k:blocks[k]['galleries'][s] for k in jobs}
            masks576={};kv={}
            for m in b.a.MODELS:
                inp=v['mppeval'+m]
                assert gal['pages']==inp['pages'] and len(gal['items'])==len(inp['questions'])
                plan=inp['plan']
                assert plan==masks(None if m=='s' else inp['metadata']['weights'])
                assert len(plan['equal'])==768 and set(map(len,plan['rows']))=={384}
                kv[m]=inp['kv']
                if m!='s':
                    assert v['kdeval'+m]['visual']==inp['metadata']['visual']
                    level=v['kdeval'+m]['levels'][2]
                    correct=planner(inp['metadata']['weights'])[2]
                    assert correct['k']==576 and all(level[k]==x for k,x in correct.items())
                    masks576[m]=correct['ids'][0]
                    assert set(plan['rows'][1])<set(masks576[m])<set(plan['equal'])
            for t,ref in enumerate(gal['items']):
                r=pages['rows'][count]
                assert (r['group'],r['iteration'],r['target'])==(group,t,ref['page'])
                raw={}
                for m in '37':
                    q=v['mppeval'+m]['questions'][t]
                    ans=v['kdeval'+m]['levels'][2]['answers'][t]
                    assert q['qid']==ans['key']==ref['qid'] and q['question_sha']==ref['qsha']
                    assert ans['user_sha']==q['user_sha']
                    raw[m+'.split']=ans['outputs'][j]
                live=v['paeval3']['questions'][t]
                assert live['qid']==ref['qid'] and live['qsha']==ref['qsha']
                assert live['pack']==v['mppeval3']['questions'][t]['pack']
                ex=raw['3.single']=live['answers']['B576']
                assert ex['pick'] is None and ex['ids']==masks576['3']
                assert tuple(raw)==b.PATHS
                yield count,ref['labels'],raw,kv
                count+=1
    assert count==834


def generate(work,root,check=None):
    pages,parents=verify_inputs(work,root,check)
    normal,_,_=b.collect(root,pages)
    counts={path:Counter(calls=0,blank=0,reserved=0,ties=0,caps=0,half=0,length32=0) for path in b.PATHS}
    revised={k:[] for k in b.PATHS}
    memory={m:[] for m in b.a.MODELS}
    strings=[]
    for i,labels,outputs,kv in scan(work,pages):
        for m in memory:memory[m].append(kv[m])
        strings.append({k:q['pred'] for k,q in outputs.items()})
        for k,q in outputs.items():
            word=q['pred'].strip().lower()
            pre,post=scores(labels,q['pred'])
            if check is not None:check(labels,q['pred'],pre,post)
            assert 1<=q['generated']<=32 and (not q['capped'] or q['generated']==32)
            assert math.isfinite(q['margin']) and q['margin']>=0
            tie=int(q['margin']==0);cap=int(q['capped'])
            assert normal[i][k]==dict(score=pre[0],exact=pre[1],cap=cap,tie=tie)
            if pre!=post:
                assert word=='none' and pre==(0,0) and post[1]==int(post[0]==1.)
                revised[k].append([i,post[0]])
            counts[k].update(calls=1,blank=int(not word),reserved=int(word=='none'),
                             ties=tie,caps=cap,half=int(pre[0]==.5),length32=int(q['generated']==32))
    prefix={m:dict(galleries=184,instances=len(v),lengths=[384,768],per_page=(405 if m=='s' else 768),
                   bank_bytes=[min(v),max(v)]) for m,v in memory.items()}
    duplicates=[{k:strings[i][k]!=strings[j][k] for k in b.PATHS} for i,j in pages['duplicates']]
    data=dict(version=1,parents=parents,records=len(strings),prefixes=prefix,duplicate_text=duplicates,
              auxiliary={k:dict(v,changes=revised[k]) for k,v in counts.items()})
    b.validate(data,pages,root)
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=Path('work'))
    args=parser.parse_args()
    os.umask(0o077)
    root=args.work/'graded'
    out=generate(args.work,root)
    store_grade(out,root/b.FILE)
    assert b.read(root)[1]==out
    print(out['records'],out['prefixes'])
