"""Attach cap flags and first-token tie flags in grade order for the matched rates experiment."""
import argparse
from pathlib import Path
from analysis import rate_limits as bounds
from analysis import rates
from .rates import generate,KEYS
from .score import read,item,store_grade

def flags(settings,answers):
    out={'cap':[],'tie':[]}
    for t in rates.RATES:
        i=int(t[1])-1
        index=settings[i]['lookup']['native' if t[0]=='n' else 'fixed']
        row=answers[i]['outputs']
        for arm in rates.ARMS:
            side=0 if arm=='B' else int(arm[1])
            a=row[index[side][arm[0]]]
            out['cap'].append(int(a['capped']))
            out['tie'].append(int(a['margin']==0))
    return out

def enrich(root,key):
    source=generate(root,key)
    spec=read(root/key/'spec.json')
    records=[]
    for i in range(spec['blocks']):
        data=read(item(root,key,i))
        for g in data['galleries']:
            for answers in zip(*(r['answers'] for r in g['levels']),strict=True):
                assert len({t['key'] for t in answers})==1
                records.append((data['key'],flags(spec['settings'],answers)))
    records.sort(key=lambda t:t[0])
    ids={uid:i for i,uid in enumerate(sorted({t[0] for t in records}))}
    for row,(uid,additional) in zip(source['examples'],records,strict=True):
        assert row['group']==ids[uid]
        row.update(additional)
    return source

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    for key in args.keys:
        src=enrich(args.work,key)
        dest=args.work/'graded'/'limits'/(key+'.json.gz')
        store_grade(src,dest)
        assert src==bounds.read(dest)
        print(key,bounds.totals(src))

if __name__=='__main__':main()
