"""Build within-request agreement classes with no stored text, labels or cross-request links."""
import argparse
from pathlib import Path
import os
from analysis import rates, switches, receipt_rates
from .score import read, item, store_grade
from .receipt_rates import KEYS, generate as grades


def traces(settings, ans, slot):
    ids = {'B':{}, 'O':{}}
    rows = []
    for t in rates.RATES:
        h = int(t[1])-1
        lookup = settings[h]['lookup']['native' if t[0]=='n' else 'fixed']
        assert lookup[0]['B']==lookup[1]['B']
        now = []
        for arm in ('B','O'):
            v = ans[h]['outputs'][lookup[slot][arm]]
            obs = (v['pred'],v['generated'],v['capped'])
            now.append(ids[arm].setdefault(obs,len(ids[arm])))
        rows.append(now)
    return rows


def generate(root,key,require=False):
    src = grades(root,key)
    if require:
        assert src == receipt_rates.read(receipt_rates.DATA / (key+'.json.gz'))
    cfg = read(root/key/'spec.json')
    blocks = sorted((read(item(root,key,i)) for i in range(src['groups'])),key=lambda b:b['key'])
    assert len({b['key'] for b in blocks}) == len(blocks)
    rows = []
    for g,case in enumerate(blocks):
        for f,gal in enumerate(case['galleries']):
            for j,ans in enumerate(zip(*(u['answers'] for u in gal['levels']),strict=True)):
                row = src['examples'][len(rows)]
                assert (g,f,j)==(row['group'],row['display'],row['prompt'])
                rows.append(dict(group=g,display=f,prompt=j,slot=row['slot'],
                                 traces=traces(cfg['settings'],ans,row['slot'])))
    assert len(rows)==len(src['examples'])
    return dict(name=key,levels=list(rates.RATES),vectors=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    obj=generate(args.work,args.key,args.require_identical)
    out=args.work/'graded'/'switches'
    store_grade(obj,out/(args.key+'.json.gz'))
    assert obj==switches.read(args.key,out)
    if args.require_identical:
        assert obj==switches.read(args.key)
    print(args.key,len(obj['vectors']))
