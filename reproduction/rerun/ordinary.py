"""Regrade direct and routed baselines on the same original requests as the four corners."""
import argparse
import os
from pathlib import Path

from . import score as source
from analysis import ordinary


def marks(row, labels, src, *, doc=False):
    text = row['pred']
    if doc:
        g = source.grade(text,labels)
        return g['anls'],int(g['correct']),int(row['capped'])
    g = source.score(src,text,labels)
    return int(g['correct']),int(g['strict']),int(row['capped'])


def grade_row(labels, src, base, raw, ref, *, doc=False):
    # Compare the same neutral and two naturally unweighted allocations before
    # any aggregation. All three shared anchors are retained in the table.
    d = ref['slot']
    b, o, a = 4, 8-8*d, 8*d
    cells = dict(B=raw[b],M=raw[5-2*d],C=raw[7-6*d],O=raw[o],Opp=raw[a])
    if doc:
        cells['E'] = raw[9+d]
    result = {}
    for name, response in (cells|base).items():
        result[name] = list(marks(response,labels,src,doc=doc))
    for name, i in zip(['B','O','Opp'],(b,o,a)):
        assert result[name] == [ref[k][i] for k in ('score','exact','cap')]
    strings = [int(cells[z]['pred']!=base['plain'+z]['pred']) for z in ('B','O','Opp')]
    keys = ('group','display','iteration','slot','annotated')
    return dict(**{k:ref[k] for k in keys},scores=result,string_drift=strings)


def controlled(root, key, grid):
    src = 'photo' if key[1]=='h' else 'cord'
    parent = 'p'+key[1:]
    pairs, _, _ = source.inventory(root,src,'eval')
    lookup = {uid:j for j,uid in enumerate(sorted(u for u,_ in pairs))}
    rows = []
    for i,(uid,items) in enumerate(pairs):
        before = source.read(source.item(root,parent,i))
        after = source.read(source.item(root,key,i))
        assert before['key']==after['key']==uid
        for f, (u,v) in enumerate(zip(before['orders'],after['orders'],strict=True)):
            for j, p in enumerate(u['prompts']):
                ref = grid[lookup[uid],f,j]
                assert ref['annotated']==(j//2 ^ (j%2) ^ f)
                d = ref['slot']
                a = p['answers']
                base = dict(full=a['dense'],equal=a['balanced'],attention=a['native'],
                            cosine=a['anchor'],checker=a['grid'],diverse=a['div'],global_rank=a['vit'],
                            hard=a['early'+str(d)],plainB=a['split'],
                            plainO=a['mix1' if d else 'mix7'],plainOpp=a['mix7' if d else 'mix1'])
                for q in [0,1,2,3,4,5,6,7,8]:
                    t = 8-q if d else q
                    names = ['early1','mix1','mix2','mix3','split','mix5','mix6','mix7','early0']
                    base['quota'+str(q)] = a[names[t]]
                assert base['hard']==base['quota8'] and base['plainO']==base['quota7']
                raw = v['cases'][j]['answers']['text']
                rows.append(grade_row(items[ref['annotated']^f],src,base,raw,ref))
    return rows


def documents(root,key,grid):
    clusters = source.selection(source.read(root/'mp_data/index.json')['rows'],False,0,0)
    order = {uid:j for j,uid in enumerate(sorted(c['key'] for c in clusters))}
    rows = []
    display = 0
    for i,c in enumerate(clusters):
        batch = source.read(source.item(root,key,i))
        assert batch['key']==c['key']
        for gallery, generated in zip(c['galleries'],batch['galleries'],strict=True):
            for j,(item,q) in enumerate(zip(gallery['items'],generated['questions'],strict=True)):
                ref = grid[order[c['key']],display,j]
                assert ref['annotated']==item['page'] and item['qid']==q['qid']
                d = ref['slot']
                a = q['ordinary']
                base = dict(full=q['dense'],equal=q['controls']['equal'],plainB=a[1],plainO=a[2-2*d],
                            plainOpp=a[2*d],hard=a[3+d])
                if key!='mppevals':
                    base.update(attention=q['controls']['native'],cosine=q['controls']['anchor'])
                rows.append(grade_row(item['labels'],'document',base,q['main'],ref,doc=True))
            display += 1
    return rows

def generate(root,key):
    original = source.generate(root,key)
    g = {(v['group'],v['display'],v['iteration']):v for v in original['examples']}
    rows = (documents if key in source.DOC else controlled)(root,key,g)
    rows.sort(key=lambda t:(t['group'],t['display'],t['iteration']))
    data = dict(name=key,groups=original['groups'],examples=rows)
    ordinary.check(data,original)
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys', nargs='+', choices=source.KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    os.umask(0o077)
    source.check_modules()
    for key in args.keys:
        output=args.work/'graded'/'ordinary'/(key+'.json.gz')
        source.store_grade(generate(args.work,key),output)
        print(output)
