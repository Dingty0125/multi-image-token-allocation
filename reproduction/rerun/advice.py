"""Archive advice grades, equivalence classes of prompts, and preview choices."""
import argparse
from pathlib import Path
from .score import (amount, checked, clean, digest, inventory, item, parse, plan, read,
                    request, request_choice, score, store_grade, PHOTO, CORD)
from analysis.advice import DATA, load


def generate(root, key):
    if key not in PHOTO+CORD:
        raise KeyError(key)
    for t in plan([key]):
        checked(t,root)
    source = 'photo' if key in PHOTO else 'cord'
    groups, _, hashes = inventory(root, source, 'eval')
    ids = {u:i for i,u in enumerate(sorted(u for u, _ in groups))}
    classes = {k:{} for k in ('text','bare','advice','label')}
    def encode(k,x):
        return classes[k].setdefault(x,len(classes[k]))
    rows = []
    parents, hints = 'p'+key[1:], 'r'+key[1:]
    assert read(root/parents/'spec.json')['index'] == hashes
    for i,(uid,items) in enumerate(groups):
        path, aux = item(root,parents,i), item(root,hints,i)
        x, y, a = read(path),read(aux),read(item(root,key,i))
        assert x['key']==y['key']==a['key']==uid
        assert a['parent']==y['parent']==digest(path) and a['relay']==digest(aux)
        labels = [amount(z['totals'][0]) if source=='cord' else clean(z['label']) for z in items]
        assert labels[0]!=labels[1] and None not in labels
        for f,(orig,old,cur) in enumerate(zip(x['orders'],y['orders'],a['orders'],strict=True)):
            assert f==orig['flip']==old['flip']==cur['flip']
            cases = cur['cases']
            assert len(cases)==7 and cases[4]['user']==orig['removed']['user']
            for h in (0,1):
                assert cases[5+h]['user']==old['hints'][h]['user']
            for j, prompt in enumerate(orig['prompts']):
                query = request(source,items,*divmod(j,2))
                d = request_choice(query,orig['signals'])
                a0,b0 = orig['signals'][parse(query)[1]]['yn' if source=='photo' else 'll']['scores']
                assert prompt['user']==cases[j]['user']==x['orders'][1-f]['prompts'][j]['user']
                ref = (j//2)^(j%2)
                def grade(h,selected):
                    raw = cases[5+h]['answers']['text']
                    return [score(source,u['pred'],items[selected])['correct'] for u in raw]
                grades = [grade(h,ref) for h in (0,1)]
                opposite = grade(d,1-ref)
                assert all(x+y<=1 for x,y in zip(grades[d],opposite,strict=True))
                rows.append(dict(group=ids[uid], display=f, iteration=j, slot=ref^f, d=d,
                                 tie=int(a0==b0), label=encode('label',labels[ref]),
                                 text=encode('text',tuple(prompt['user'])),
                                 bare=encode('bare',tuple(cases[4]['user'])),
                                 advice=encode('advice',tuple(cases[5+d]['user'])),
                                 ordinals=grades, rival=opposite))
    return dict(name=key, rows=sorted(rows,key=lambda r:(r['group'],r['display'],r['iteration'])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=PHOTO+CORD)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    for k in args.keys:
        x=generate(args.work,k)
        target=args.work/'graded'/'advice'/(k+'.json.gz')
        store_grade(x,target)
        identical=x==load(DATA/target.name)
        print(k,len(x['rows']),'requests. Matches archived grades',identical)
        if not identical and args.require_identical:
            raise ValueError('different grades')


if __name__=='__main__':
    main()
