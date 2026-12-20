"""Regrade the expansions against both source labels. No generative model is invoked."""
import argparse
import os
from hashlib import sha256
from pathlib import Path
from .score import read,item,inventory,request,amount,clean,store_grade
from .sides import generate as regrade_sides
from .competitors import classify
from analysis import rivals


def generate(root,key):
    if key not in rivals.KEYS:raise KeyError(key)
    data,_=regrade_sides(root,key)
    assert not data['smoke'] and data['name']==key
    src=data['dataset']
    groups=inventory(root,src,'eval')[0]
    ids={uid:i for i,uid in enumerate(sorted(t for t,_ in groups))}
    assert len(ids)==len(groups)==data['groups']
    out=[]
    for i,(uid,labels) in enumerate(groups):
        compare=(lambda x:amount(x['totals'][0])) if src=='cord' else (lambda x:clean(x['label']))
        assert len({compare(t) for t in labels})==2
        raw=read(item(root,key,i))
        assert raw['key']==uid and len(raw['galleries'])==2
        for display,gal in enumerate(raw['galleries']):
            assert [len(p['answers']) for p in gal['levels']]==[4]*4
            for j in range(4):
                x,b=divmod(j,2)
                target,rival=labels[x^b],labels[x^b^1]
                prompt=sha256(request(src,labels,x,b).encode()).hexdigest()
                pos=display*4+j
                previous=data['examples'][ids[uid]*8+pos]
                assert previous['annotated']==(x^b^display) and ids[uid]==previous['group']
                record={k:previous[k] for k in ('slot','annotated','cap','tie','group')}
                record.update(position=pos,score='',exact='')
                for level in gal['levels']:
                    q=level['answers'][j]
                    assert q['prompt_sha']==prompt and q['key']==j and len(q['outputs'])==4
                    for a in q['outputs']:
                        main,literal,bad=classify(src,a['pred'],target,rival)
                        assert not bad or main=='U'
                        for field,c in zip(('score','exact'),(main,literal),strict=True):
                            ix=len(record[field])
                            assert (c=='T')==previous[field][ix]
                            assert int(a['capped'])==previous['cap'][ix]
                            assert int(min(a['gaps'])==0)==previous['tie'][ix]
                            record[field]+=c
                out.append(record)
    out.sort(key=lambda t:(t['group'],t['position']))
    result={k:data[k] for k in ('name','groups','dataset','mass','levels')}
    result['rows']=out
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys',nargs='+',choices=rivals.KEYS)
    parser.add_argument('--work',type=Path,default=Path('work'))
    parser.add_argument('--require-identical',action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    for key in args.keys:
        obj=generate(args.work,key)
        target=args.work/'graded'/'rivals'/(key+'.json.gz')
        store_grade(obj,target)
        assert obj==rivals.read(key,target)
        if args.require_identical:assert obj==rivals.read(key)
        print(key,len(obj['rows']),'requests')


if __name__=='__main__':
    main()
