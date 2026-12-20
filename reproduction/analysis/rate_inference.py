"""Per-reader retention contrasts in a single paired family."""
import argparse
import numpy as np
from .inference import analyze_matrix
from .rates import means,read,DATA


def contrasts():
    names=[f'n{i}.'+k for i in range(1,5) for k in ('O-B','M-C','M-B','C-B')]
    names+=[f'f{i}.M-C' for i in (1,2,3)]
    names+=['n4-n1.'+k for k in ('M-C','M-B','C-B')]
    names+=['f4-f1.M-C','n3-n2.M-C']
    assert len(set(names))==24
    return names


def results(src,permutations=True):
    cols=means(src)
    names=contrasts()
    for name in names:
        first,measure=name.split('.')
        if '-' in first:
            u,v=first.split('-')
            u='n4' if u=='f4' else u
            cols[name]=np.subtract(cols[u+'.'+measure],cols[v+'.'+measure])
    return analyze_matrix(names,np.column_stack([cols[z] for z in names]),permutations=permutations)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+')
    args=p.parse_args()
    for name in args.keys:
        out=results(read(DATA/(name+'.json.gz')))
        for k,y in out['scores'].items():
            print(name,k,round(y['est']*100,4),
                  [round(y[t]*100,4) for t in ('sim_lo','sim_hi') if t in y],
                  round(out['paired_sign'][k]['flip_holm'],6))
