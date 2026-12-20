"""Recover every source from the recorded preview alone, then open the grade records."""
import argparse
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
from .preview import choose,replay

DATA=Path(__file__).resolve().parents[1]/'data'
NAMES={'pheval3':1088,'pheval7':1088,'pceval3':288,'pceval7':288,'rktrain3':1488}


def direction(scores,negative):
    """Two scores in display order and one bit from the visible request. Ties go to slot zero."""
    if type(negative) is not bool or len(scores)!=2:
        raise ValueError('invalid preview')
    if any(type(v) not in (float,int) or not math.isfinite(v) for v in scores):
        raise ValueError('expected two finite numbers')
    a,b=scores
    return int(b<a if negative else b>a)


def decode(key,rows):
    if key not in NAMES or len(rows)!=NAMES[key]//2:raise ValueError('incorrect number of cue pairs')
    values=[]
    ties=0
    for row in rows:
        if key.startswith('ph'):
            if len(row)!=2 or any(len(x)!=2 for x in row):raise ValueError('invalid Yes/No scores')
            if any(type(z) not in (float,int) or not math.isfinite(z) for x in row for z in x):
                raise ValueError('invalid logit')
            scores=[yes-no for yes,no in row]
        else:
            scores=row
            choose(scores)
        ties+=int(scores[0]==scores[1])
        values.extend(direction(scores,negative) for negative in (False,True))
    return values,ties


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def decide(root=DATA):
    # This stage has access only to the two preview files. No reader predictions enter.
    table=load(root/'cue_scores.json.gz')
    if set(table)!=set(NAMES):raise ValueError('unexpected preview tables')
    outputs={key:decode(key,table[key]) for key in NAMES}
    outputs['pages']=(replay(root/'preview.json.gz'),0)
    return outputs


def mapping():
    out={}
    for domain in ('h','c'):
        for reader in ('3','7'):
            original='p'+domain+'eval'+reader
            fixed=original[:-1]+'3'
            for subpath in ('grids','ordinary'):
                out[subpath+'/m'+original[1:]]=original
            for subpath in ('rates','limits'):
                out[subpath+'/k'+domain+'eval'+reader]=fixed
    for reader in ('3','7','s'):
        for subpath in ('grids','ordinary'):
            out[subpath+'/mppeval'+reader]='pages'
        if reader!='s':
            for subpath in ('rates','limits'):
                out[subpath+'/kdeval'+reader]='pages'
            out['receipts/rktrain'+reader]='rktrain3'
            out['strength/skytrain'+reader]='rktrain3'
            out['receipts/acctrain'+reader]='rktrain3'
    out['receipts/oitrain3']='rktrain3'
    for name in ('poeval7','poevals'):
        out['page_onset/'+name]='pages'
    return out


def compare(picks,rows):
    if len(picks)!=len(rows) or any(x!=y['slot'] for x,y in zip(picks,rows,strict=True)):
        raise ValueError('decision mismatch')
    return sum(x==y['annotated'] for x,y in zip(picks,rows,strict=True))


def selected_record(picks,example):
    """A single chosen case inherits its orientation from one specific archived request."""
    ordinal=example.get('ordinal')
    if (type(ordinal) is not int or ordinal!=1257 or type(example.get('group')) is not int
        or example['group']!=ordinal//8 or not 0<=ordinal<len(picks)):
        raise ValueError('wrong selected request')
    slot=example.get('slot')
    if type(slot) is not int or slot!=picks[ordinal] or slot not in (0,1):
        raise ValueError('decision mismatch in selected request')


def audit(choices,root=DATA):
    out={k:dict(requests=len(v),ties_in_score_pairs=n,first=v.count(0),second=v.count(1),
                decision_sha256=sha256(bytes(v)).hexdigest(),records=[]) for k,(v,n) in choices.items()}
    for f,k in mapping().items():
        path=root/(f+'.json.gz')
        if not path.is_file():continue
        rows=load(path)['examples']
        hits=compare(choices[k][0],rows)
        if hits!=out[k].setdefault('hits',hits):raise ValueError('inconsistent labels')
        out[k]['records'].append(f)
    case='receipts/dense-case'
    target=root/(case+'.json.gz')
    if target.is_file():
        selected_record(choices['rktrain3'][0],load(target))
        out['rktrain3']['records'].append(case)
    for k,r in out.items():
        if not r['records']:raise ValueError('nothing verified for '+k)
        r['misses']=r['requests']-r['hits']
    for k in ('pheval','pceval'):
        out[k+'7']['different_from_3b']=sum(x!=y for x,y in zip(choices[k+'7'][0],choices[k+'3'][0],strict=True))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DATA,help='directory with cue_scores.json.gz and preview.json.gz')
    p.add_argument('--decisions-only',action='store_true',help='read only the two numerical preview files')
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    decisions=decide(args.data)
    if args.decisions_only:
        print(json.dumps({k:v for k,(v,n) in decisions.items()}))
        return
    table=audit(decisions,args.data)
    if args.json:print(json.dumps(table,sort_keys=True,indent=2))
    else:
        print('Preview, requests, first, second, hits, misses, tied score pairs, exports checked')
        for k,z in table.items():
            print(k,*(z[t] for t in ['requests','first','second','hits','misses','ties_in_score_pairs']),len(z['records']))


if __name__=='__main__':main()
