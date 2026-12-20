"""Equality of recorded ordinary outputs. Drop every string before writing data."""
from itertools import product
import argparse
import os
from pathlib import Path

from . import score as s
from analysis import matches as stats
from crossed_design import orient,plan, RANK


def signature(answer):
    assert type(answer['generated'])==int
    return answer['pred'], answer['generated'], int(answer['capped'])


def compress(src, target, one, two, *, extra=None):
    # A case has ordinary cells followed by M,C. Compare raw strings before
    # converting even numbers to their task-specific classes.
    def marks(rows):
        return [s.score(src,r['pred'],target)['correct'] for r in rows]
    a,b=map(marks,(one,two))
    assert len(one)==len(two) and len(one)>=5
    same_score=(a[:-2]==b[:-2])
    same=tuple(map(signature,one[:-2]))==tuple(map(signature,two[:-2]))
    assert not same or same_score
    v=dict(grade=int(same_score),strict=int(same),direction=[a[-2]-a[-1],b[-2]-b[-1]])
    if extra is not None:
        queries,anchors=extra
        q,r=(tuple(map(signature,seq)) for seq in queries)
        both=int(same and q==r)
        assert len(q)==len(r)==len(anchors)
        v.update(both=both,stable=int(both and q==tuple(signature(one[i]) for i in anchors)))
    return v


def crossed(root,domain,src,groups):
    out=[]
    for i,(uid,items) in enumerate(groups):
        def files(prefix):
            return [s.read(s.item(root,prefix+domain+'eval'+m,i)) for m in '37']
        parents=files('p')
        runs=files('y')
        assert all(row['key']==uid for row in parents+runs)
        for f,d in product(range(2),repeat=2):
            layout=plan({m:parent['weights'][::1-2*f] for m,parent in zip(RANK,parents,strict=True)})
            x,y=[run['orders'][f] for run in runs]
            assert x['plan']==y['plan']==layout and x['flip']==y['flip']==f
            readers=[z['hints'][d] for z in (x,y)]
            assert readers[0]['all_input_ids']==readers[1]['all_input_ids']
            assert readers[0]['pack']['pos_sha']==readers[1]['pack']['pos_sha']
            grid={}
            for j,reader in enumerate(readers):
                for rank in RANK:
                    q=orient(d)
                    idx=layout['methods'][rank]['outputs']
                    order=[q[k] for k in ['Eopp','Z','B','O','E','M','C']]
                    answers=[reader['answers'][idx[k]] for k in order]
                    normal=[reader['ordinary'][layout['recipe'][idx[k]][0]] for k in order[:-2]]
                    grid[j,rank]=answers,normal
            for tag in ('reader','rank'):
                for k in (0,1):
                    cells=[grid[j,RANK[k]] if tag=='reader' else grid[k,RANK[j]] for j in (0,1)]
                    (a,plain),(b,other)=cells
                    out.append(dict(group=i,test=tag,fixed=k,display=f,arm=d,
                           **compress(src,items[d^f],a,b,extra=((plain,other),range(5)))))
    return out


def original(root,domain,src,groups):
    out=[]
    sweep=['early1','mix1','mix2','mix3','split','mix5','mix6','mix7','early0']
    for i,(uid,items) in enumerate(groups):
        for model,m in enumerate('37'):
            p=s.item(root,'p'+domain+'eval'+m,i)
            b=s.read(p)
            v=s.read(s.item(root,'m'+domain+'eval'+m,i))
            assert b['key']==v['key']==uid and v['parent']==s.digest(p)
            for f in (0,1):
                before,after=b['orders'][f],v['orders'][f]
                assert f==before['flip']==after['flip']
                choices=[]
                for j in range(4):
                    prompt=s.request(src,items,*divmod(j,2))
                    d=s.request_choice(prompt,before['signals'])
                    choices.append(d)
                    g=after['cases'][j]
                    assert g['user']==before['prompts'][j]['user']
                    n=orient(d)
                    x,y=[[g['answers'][t][n[k]] for k in ['Z','B','O','M','C']] for t in ['text','all']]
                    out.append(dict(group=i,test='timing',fixed=model,display=f,arm=j,
                               **compress(src,items[j//2^(j%2)],x,y)))
                for image in (0,1):
                    ids=[image,3-image]
                    assert all(j//2^(j%2)==image for j in ids)
                    for tag in ('reference','route'):
                        if tag=='route' and choices[ids[0]]!=choices[ids[1]]:
                            continue
                        d=image^f if tag=='reference' else choices[ids[0]]
                        arms=[];anchors=[]
                        for j in ids:
                            raw=before['prompts'][j]['answers']
                            ix=orient(d)
                            split=after['cases'][j]['answers']['text']
                            ordinary=[raw[a] for a in sweep[::1-2*d]]+[raw['dense']]
                            shared=[split[ix[t]] for t in ('Z','B','O')]
                            arms.append(ordinary+shared+[split[ix[t]] for t in ('M','C')])
                            anchors.append(shared)
                        # The first comparison already includes the three split
                        # cells. Stability also requires agreement across paths.
                        z=compress(src,items[image],*arms,extra=(anchors,[1,4,7]))
                        assert z.pop('both')==z['strict']
                        out.append(dict(group=i,test=tag,fixed=model,display=f,arm=image,
                                        correct=int(d==image^f),**z))
    return out


def generate(root,domain):
    assert domain in ('h','c')
    src={'h':'photo','c':'cord'}[domain]
    keys=[q+domain+'eval'+m for q in 'ym' for m in '37']
    for task in s.plan(keys):
        s.checked(task,root)
    groups,_,indices=s.inventory(root,src,'eval')
    for m in '37':
        assert indices==s.read(root/('p'+domain+'eval'+m)/'spec.json')['index']
    rows=crossed(root,domain,src,groups)+original(root,domain,src,groups)
    data=dict(name=src,groups=len(groups),rows=rows)
    stats.check(data)
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('domains',nargs='+',choices=['h','c'])
    parser.add_argument('--work',type=Path,default=Path('work'))
    a=parser.parse_args()
    os.umask(0o077)
    s.check_modules()
    for domain in a.domains:
        d=generate(a.work,domain)
        path=a.work/'graded'/'matches'/(d['name']+'.json.gz')
        s.store_grade(d,path)
        print(path)
