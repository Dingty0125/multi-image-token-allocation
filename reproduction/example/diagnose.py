"""Run the four-condition comparison on a paired score table, with one reader and one task."""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from analysis.matched_effects import design,EFFECTS
from analysis.panels import intervals

COLUMNS=('group','request','width','B','M','C','O')


def table(stream):
    reader=csv.reader(stream,strict=True)
    if tuple(next(reader,[]))!=COLUMNS:
        raise ValueError('expected '+','.join(COLUMNS))
    rows=defaultdict(dict)
    for i,row in enumerate(reader,2):
        if len(row)!=len(COLUMNS) or not all(v.strip()==v and v for v in row):
            raise ValueError(f'bad field count, whitespace or empty field at row {i}')
        a,b,w,*grades=row
        k=int(w)
        if k<=0 or str(k)!=w:
            raise ValueError(f'width must be a positive integer at row {i}')
        g=tuple(float(x) for x in grades)
        if any(not 0<=v<=1 for v in g):
            raise ValueError(f'scores must be finite in [0,1] at row {i}')
        if (a,b) in rows[k]:
            raise ValueError(f'duplicate group and request for width {k}')
        rows[k][a,b]=g
    if not rows:raise ValueError('no paired scores')
    widths=sorted(rows)
    ids=sorted(rows[widths[0]])
    groups=defaultdict(list)
    for key in ids:groups[key[0]].append(key)
    if len(groups)<2:raise ValueError('need at least two independent groups')
    for k in widths[1:]:
        if rows[k].keys()!=rows[widths[0]].keys():
            raise ValueError(f'group and request identifiers must agree at width {k}')
    # Every row counts equally within its group. All groups have equal weight.
    cells=np.asarray([[[math.fsum(rows[k][r][j] for r in index)/len(index) for j in range(4)]
                       for k in widths] for index in groups.values()])
    return widths,len(ids),cells


def paired(matrix,labels,seed,draws):
    n=len(matrix)
    rng=np.random.default_rng(seed)
    means=matrix.mean(0)
    if not np.isfinite(means).all():raise ArithmeticError('non-finite average')
    if (np.ptp(matrix,axis=0)<=1.e-12).all():
        return {'critical':None,'draws':0,'simultaneous':labels,
                'scores':{t:{'est':float(v),'se':0.} for t,v in zip(labels,means,strict=True)}}
    # Use batches of count vectors to avoid storing draws x groups x contrasts.
    out=np.empty((draws,len(labels)))
    size=max(1,min(128,1000000//n))
    for start in range(0,draws,size):
        count=min(draws-start,size)
        picked=rng.integers(n,size=(count,n))
        picked+=np.arange(count)[:,None]*n
        freq=np.bincount(picked.ravel(),minlength=count*n).reshape(count,n)
        out[start:start+count]=(freq/n)@matrix
    return intervals(means,out,labels)


def analyze(stream,seed=261222,draws=10000):
    widths,total,x=table(stream)
    if type(draws) is not int or draws<100:
        raise ValueError('at least 100 paired bootstrap draws required')
    eff=design(x)
    labels=[str(k)+'.'+term for k in widths for term in EFFECTS]
    mat=eff.reshape(len(x),-1)
    if len(widths)>1:
        labels.append('change.M-C')
        j=EFFECTS.index('M-C')
        mat=np.column_stack((mat,eff[:,-1,j]-eff[:,0,j]))
    report=paired(mat,labels,seed,draws)
    return dict(groups=len(x),requests=total,widths=widths,seed=seed,
                cells={str(k):dict(zip('BMCO',row.tolist())) for k,row in zip(widths,x.mean(0),strict=True)},
                joint=report)


def export(run,source,metric,schedule,destination):
    from analysis import rates
    if run.startswith('rktrain'):
        from analysis.receipt_rates import read,DATA
        obj=read((source/'receipts' if source else DATA)/(run+'.json.gz'))
    else:
        obj=rates.read((source/'rates' if source else rates.DATA)/(run+'.json.gz'))
    step=192 if obj['dataset']=='mp' else 96
    writer=csv.writer(destination,lineterminator='\n')
    writer.writerow(COLUMNS)
    for i,row in enumerate(obj['examples']):
        for j in range(4):
            t='n'+str(j+1) if schedule=='native' or j==3 else 'f'+str(j+1)
            d=row['slot']
            ix=[7*rates.RATES.index(t)+z for z in (0,1+d,3+d,5+d)]
            writer.writerow([row['group'],i,step*(j+1),*[row[metric][v] for v in ix]])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    a=p.add_subparsers(dest='mode',required=True)
    e=a.add_parser('export',help='write four columns of matched archived grades to standard output')
    e.add_argument('run',choices=[u+m for u in ('kheval','kceval','kdeval','rktrain') for m in '37'])
    e.add_argument('--source',type=Path)
    e.add_argument('--metric',choices=['score','exact'],default='score')
    e.add_argument('--schedule',choices=['native','fixed'],default='native')
    b=a.add_parser('check',help='read the seven-column CSV file, or - for standard input')
    b.add_argument('input')
    b.add_argument('--json',action='store_true')
    b.add_argument('--seed',type=int,default=261222)
    arg=p.parse_args()
    if arg.mode=='export':
        return export(arg.run,arg.source,arg.metric,arg.schedule,sys.stdout)
    if arg.input=='-':
        result=analyze(sys.stdin,arg.seed)
    else:
        with open(arg.input,encoding='utf-8-sig',newline='') as f:result=analyze(f,arg.seed)
    if arg.json:
        print(json.dumps(result,allow_nan=False,indent=2))
        return
    joint=result['joint']
    print(result['groups'],'groups,',result['requests'],'requests per width')
    print('Widths       B       M       C       O      (points)')
    for k,row in result['cells'].items():
        print(f'{k:>6}'+''.join(f'{100*v:8.2f}' for v in row.values()))
    print('Effect         Estimate          Joint 95% interval (points)')
    for name,v in joint['scores'].items():
        band=f"[{100*v['sim_lo']:7.2f}, {100*v['sim_hi']:7.2f}]" if 'sim_lo' in v else 'unavailable'
        print(f"{name:<15}{100*v['est']:8.2f}          {band}")


if __name__=='__main__':main()
