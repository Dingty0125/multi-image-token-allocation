"""Check the preview log likelihoods and align anonymous decisions with both native rate archives."""
import argparse
from pathlib import Path
import math
from .score import read,selection,digest,item,doc_choice,plan,checked,store_grade
from .rate_limits import enrich


def check(obj,per,smoke):
    assert obj['visual']==2*per and 0<obj['steps']<=512 and obj['prefix']>0
    assert obj['extra_text']==2*(obj['prefix']+obj['steps'])
    assert len(obj['scores'])==len(obj['logp'])==2
    assert all(math.isfinite(v) and v<=0 for t in obj['logp'] for v in t)
    ix=doc_choice({'signals':{'ll':obj}})
    assert obj['rank']==[ix,1-ix]
    assert (not smoke and 'first_cos' not in obj) or (smoke and obj['first_cos']>.999)
    return ix,int(obj['scores'][0]==obj['scores'][1])


def generate(root,key,readers='37'):
    assert key in ('pwsm3','pweval3') and readers in ('3','37')
    for task in plan([key]):checked(task,root)
    spec=read(root/key/'spec.json')
    previous=spec['source']
    smoke=spec['smoke']
    parent=read(root/previous/'spec.json')
    assert spec['sources']==dict(parent['sources'],**{'preview_width.py':spec['sources']['preview_width.py']})
    assert spec['selector']==parent['selector']
    assert spec['per_page']==[192,96] and spec['versions']==parent['versions']
    manifest=root/'mp_data/index.json'
    assert spec['index']==parent['index']==digest(manifest)
    parts=selection(read(manifest)['rows'],smoke,0,int(smoke))
    group={s:i for i,s in enumerate(sorted(z['key'] for z in parts))}
    assert len(group)==spec['blocks']==len(parts)==(1 if smoke else 173)
    rows=[];seconds=0.;displays=0
    for i,part in enumerate(parts):
        file=item(root,previous,i)
        old=read(file)
        obj=read(item(root,key,i))
        assert obj['key']==part['key']==old['key'] and obj['parent']==digest(file)
        assert obj['seconds']>0
        seconds+=obj['seconds']
        rate_rows=[]
        if not smoke:
            for m in readers:
                rate=read(item(root,'kdeval'+m,i))
                assert rate['key']==part['key'] and len(rate['galleries'])==len(part['galleries'])
                rate_rows.append(rate)
        for j,(inp,a,b) in enumerate(zip(part['galleries'],old['galleries'],obj['galleries'],strict=True)):
            assert inp['pages']==a['pages'] and b['visual']==a['metadata']['visual']
            displays+=1
            ranks=[sorted(range(768),key=lambda k:(-w[k],k)) for w in a['metadata']['weights']]
            def ids(n):
                return [sorted(u+768*v for u in r[:n]) for v,r in enumerate(ranks)]
            assert b['long']==a['plan']['preview']==ids(192) and b['short']==ids(96)
            for t,(q,x,y) in enumerate(zip(inp['items'],a['questions'],b['questions'],strict=True)):
                assert y['qid']==q['qid']==x['qid'] and y['question_sha']==q['qsha']==x['question_sha']
                assert y['large']==x['signals']['ll']
                small,st=check(y['small'],96,smoke)
                large,lt=check(y['large'],192,smoke)
                for field in ('aligned','steps','prefix','extra_text'):
                    assert y['large'][field]==y['small'][field]
                for rate in rate_rows:
                    levels=rate['galleries'][j]['levels']
                    assert len(levels)==4
                    for level in levels:
                        answers=level['answers']
                        assert len(answers)==len(inp['items']) and answers[t]['key']==q['qid']
                        assert answers[t]['user_sha']==x['user_sha']
                rows.append(dict(group=group[obj['key']],annotated=q['page'] if not smoke else None,
                         small=small,large=large,st=st,lt=lt,extra_text=y['small']['extra_text']))
    rows.sort(key=lambda r:r['group'])
    assert len(rows)==spec['questions']==(1 if smoke else 834) and displays==(1 if smoke else 184)
    grades={}
    if not smoke:
        for m in readers:
            z=enrich(root,'kdeval'+m)
            for r,s in zip(rows,z['examples'],strict=True):
                assert (r['group'],r['large'],r['annotated'])==(s['group'],s['slot'],s['annotated'])
            grades[m]=z
    out=dict(name=key,examples=rows,groups=len(parts))
    return out,grades,dict(questions=len(rows),galleries=displays,seconds=seconds,
                           slots_repeated=len(rows),short_ties=sum(v['st'] for v in rows),
                           long_ties=sum(v['lt'] for v in rows),readers=list(grades))


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--work',type=Path,default=Path('work'))
    opts=args.parse_args()
    directory=opts.work/'graded'
    for key in ('pwsm3','pweval3'):
        out,grades,audit=generate(opts.work,key)
        store_grade(out,directory/'preview'/(key+'.json.gz'))
        for m,z in grades.items():store_grade(z,directory/'limits'/('kdeval'+m+'.json.gz'))
        print(key,audit)


if __name__=='__main__':main()
