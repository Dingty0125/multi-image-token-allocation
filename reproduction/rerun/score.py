"""Build the private grade records from a local GPU run. No model or network is required."""
from collections import Counter
import argparse
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from analysis.grids import DATA, estimates, load
from analysis.preview import choose
from .inputs import HERE, check_modules
from .jobs import checked,plan

sys.path.insert(0,str(HERE/'programs'))
from mp_design import grade
from native_pairs_design import masks,orientation,selection
from polar_design3 import amount,clean,inventory,parse,quota,request,score
from route import from_clause
from steering import signed,text

DOC = ('mppeval3','mppeval7','mppevals')
PHOTO = ('mheval3','mheval7')
CORD = ('mceval3','mceval7')
KEYS = PHOTO+CORD+DOC

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def item(root,key,i):
    return root/key/f'{i:04d}.json'

def signals(main,single,normalize):
    anchors = [q['pred'] for q in single]
    answer = [q['pred'] for q in main]
    def pair(arm):
        return [answer[orientation(i)[arm]] for i in (0,1)]
    raw = [signed(anchors,pair(m),text) for m in 'MCOX']
    changed = [signed(anchors,pair(m),normalize).changed for m in 'MCOX']
    return dict(changes=changed,raw_changes=[v.changed for v in raw],alignment=[v.agreement for v in raw])

def common(answers,marked):
    assert len(answers)==len(marked)
    return dict(score=[g.get('anls',g['correct']) for g in marked],
                exact=[int(g.get('strict',g['correct'])) for g in marked],
                cap=[int(x['capped']) for x in answers])

def request_choice(sentence,signals):
    src,name,_ = parse(sentence)
    v = signals[name]['yn' if src=='photo' else 'll']
    return from_clause(sentence,*v['scores'])

def doc_choice(q):
    # The input is a pair of scores. Never inspect answer quality or an annotated slot.
    record = q['signals']['ll']
    assert len(record['logp'])==2
    assert all(len(a)==record['steps'] for a in record['logp'])
    for scores,avg in zip(record['logp'],record['scores']):
        assert math.isclose(math.fsum(scores)/len(scores),avg,rel_tol=5e-6,abs_tol=6e-6)
    ix = choose(record['scores'])
    assert ix==record['rank'][0]
    return ix

def photos(root,key):
    src = 'photo' if key in PHOTO else 'cord'
    parent = 'p'+key[1:]
    pairs,_,hashes = inventory(root,src,'eval')
    assert hashes==read(root/parent/'spec.json')['index']
    columns = ['dense','balanced','hard','native','grid','diversity','saliency']
    rows = []
    for i,(identifier,entries) in enumerate(pairs):
        file = item(root,parent,i)
        base = read(file)
        data = read(item(root,key,i))
        assert data['parent']==digest(file) and data['key']==base['key']==identifier
        assert base['value']==data['visual']
        for f,(probe,run) in enumerate(zip(base['orders'],data['orders'],strict=True)):
            assert f==probe['flip']==run['flip'] and f<2
            expected = quota(base['weights'][::1-2*f])
            assert run['masks']==[expected[q] for q in (1,4,7) for _ in range(3)]
            single = base['single']['whole'][::1-2*f]
            cases = run['cases']
            assert len(cases)==7 and len(probe['prompts'])==4
            for j,p in enumerate(probe['prompts']):
                a,b = divmod(j,2)
                sentence = request(src,entries,a,b)
                assert parse(sentence)==(src,p['name'],p['neg'])
                d = request_choice(sentence,probe['signals'])
                y = a^b
                trial = cases[j]
                assert p['user']==trial['user']
                assert trial['checks']['text']['keys']==2*trial['checks']['text']['depth']
                main = trial['answers']['text']
                assert len(main)==9
                def marks(out):
                    return [score(src,x['pred'],entries[y]) for x in out]
                def accuracy(out):
                    return [int(g['correct']) for g in marks(out)]
                marked = marks(main)
                baseline = [p['answers'][u] for u in ('dense','balanced','early'+str(d),'native','grid','div','vit')]
                t = dict(display=f,iteration=j,annotated=y^f,slot=d,baseline=accuracy(baseline),
                         ordinal=accuracy(cases[5+d]['answers']['text']),bare=accuracy(cases[4]['answers']['text']),
                         whole_prefix=accuracy(trial['answers']['all']),**common(main,marked),
                         **signals(main,single,clean if src=='photo' else amount))
                if src=='photo':
                    t['consensus'] = [g['consensus'] for g in marked]
                rows.append((identifier,t))
    return rows,columns

def pages(root,key):
    index = root/'mp_data/index.json'
    assert digest(index)==read(root/key/'spec.json')['index']
    clusters = selection(read(index)['rows'],False,0,0)
    flags = read(root/'mp_flags/index.json')
    assert flags['index']==digest(index)
    columns = ['dense','equal','single']+([] if key.endswith('s') else ['native','anchor'])
    rows,classes = [],{}
    display = 0
    for i,cluster in enumerate(clusters):
        predicted = read(item(root,'mppeval3',i))
        reader = read(item(root,key,i))
        assert cluster['key']==predicted['key']==reader['key']
        for g,p,r in zip(cluster['galleries'],predicted['galleries'],reader['galleries'],strict=True):
            assert g['pages']==p['pages']==r['pages']
            assert r['plan']==masks(r['metadata'].get('weights'))
            for j,(ref,det,q) in enumerate(zip(g['items'],p['questions'],r['questions'],strict=True)):
                assert ref['qid']==det['qid']==q['qid']
                assert ref['qsha']==det['question_sha']==q['question_sha']
                assert q['check']['verified']==2*q['check']['layers']
                d = doc_choice(det)
                main = q['main']
                assert len(main)==13
                def mark(record):
                    return grade(record['pred'],ref['labels'])
                marked = list(map(mark,main))
                equal = mark(q['controls']['equal'])
                baseline = [q['dense'],q['controls']['equal'],q['single'][d]]
                baseline.extend(q['controls'][k] for k in columns[3:])
                group = classes.setdefault((display,q['user_sha']),len(classes))
                flag = flags['flags'][q['qid']]
                assert flag['qsha']==ref['qsha']
                t = dict(display=display,iteration=j,annotated=ref['page'],slot=d,input_group=group,
                         unmarked=int(not flag['flags']),equal_exact=int(equal['correct']),
                         baseline=[mark(x)['anls'] for x in baseline],
                         strict=[v['strict_anls'] for v in marked],plain=[mark(x)['anls'] for x in q['ordinary']],
                         **common(main,marked),**signals(main,q['single'],lambda s:s.strip().lower()))
                rows.append((cluster['key'],t))
            display += 1
    return rows,columns

def generate(root,key):
    if key not in KEYS:
        raise KeyError(key)
    for task in plan([key]):
        checked(task,root)
    rows,columns = (pages if key in DOC else photos)(root,key)
    groups = sorted({a for a,t in rows})
    ids = {name:i for i,name in enumerate(groups)}
    examples = [dict(group=ids[u],**t) for u,t in rows]
    examples.sort(key=lambda t:(t['group'],t['display'],t['iteration']))
    return dict(name=key,columns=columns,examples=examples,groups=len(ids))

def store_grade(obj,dst):
    payload = json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if dst.exists():
        if gzip.decompress(dst.read_bytes())!=payload:
            raise FileExistsError(str(dst))
        return
    dst.parent.mkdir(exist_ok=True,parents=True)
    with dst.open('xb') as f:
        f.write(gzip.compress(payload,mtime=0))

def differences(obj,expected):
    assert obj['name']==expected['name'] and obj['columns']==expected['columns']
    assert obj['groups']==expected['groups']
    changed = Counter()
    for r,x in zip(obj['examples'],expected['examples'],strict=True):
        for k in ('group','display','iteration','annotated'):
            assert r[k]==x[k]
        assert r.keys()==x.keys()
        for k,u in r.items():
            if u!=x[k]:
                changed[k]+=1
    return dict(changed)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    a = p.parse_args()
    os.umask(0o077)
    check_modules()
    for key in a.keys:
        dst = a.work/'graded'/(key+'.json.gz')
        data = generate(a.work,key)
        store_grade(data,dst)
        assert data==load(dst)
        out = estimates(data)
        print(key,'component means × 100')
        for k in ['B','M','C','O','M-C','O-B']:
            print(k,f'{out[k]*100:.4f}')
        ref = DATA/dst.name
        if ref.is_file():
            diff = differences(data,load(ref))
            print('Records changed by field',diff)
            if a.require_identical and diff:
                raise RuntimeError('the newly graded records differ from the supplied data')
        elif a.require_identical:
            raise FileNotFoundError(ref)

if __name__=='__main__':
    main()
