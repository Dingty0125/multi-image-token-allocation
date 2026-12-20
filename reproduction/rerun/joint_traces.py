"""Anonymous equality of endpoint traces within and across the two recorded executions."""
import argparse,os
from pathlib import Path
from .score import read,item,store_grade
from . import strength as rerun
from . import switches as original
from analysis import recovery as src


def build(work,m):
    assert __debug__ and m in ('3','7')
    old='rktrain'+m
    new='skytrain'+m
    trace=original.generate(work,old)
    recent=rerun.generate(work,new)
    assert len(trace['vectors'])==len(recent['examples'])==1488
    rows=[]
    loc,orig=rerun.indexes()
    for j in range(186):
        prev=read(item(work,old,j))
        nxt=read(item(work,new,j))
        assert prev['key']==nxt['key']
        rows.append((prev['key'],prev,nxt))
    assert len(set(z[0] for z in rows))==186
    out=[]
    def measure(block,f,j,coords):
        def one(pt):
            level,i=pt
            a=block['galleries'][f]['levels'][level]['answers'][j]['outputs'][i]
            return (a['pred'],a['generated'],a['capped'])
        return list(map(one,coords))
    idx_o=dict(zip(src.strength.overlap(),orig,strict=True))
    idx_r=dict(zip(src.strength.columns(),loc,strict=True))
    for g,(_,prev,nxt) in enumerate(sorted(rows,key=lambda q:q[0])):
        for f in range(2):
            for j in range(4):
                a=trace['vectors'][len(out)]
                r=recent['examples'][len(out)]
                assert all(a[k]==r[k] for k in ['group','display','prompt','slot'])
                assert (g,f,j)==(a['group'],a['display'],a['prompt'])
                names=[t+'.'+b for t in ('f1','n1','n4') for b in ('B','O14.'+str(a['slot']))]
                x=measure(prev,f,j,[idx_o[k] for k in names])
                y=measure(nxt,f,j,[idx_r[k] for k in names])
                # Each arm has its own classes. The three widths of each execution are compared separately.
                labels=[]
                for u in (0,1):
                    classes={}
                    labels.append([classes.setdefault(v,len(classes)) for v in x[u::2]+y[u::2]])
                    for i,k in enumerate(('f1','n1','n4')):
                        for t,h in enumerate(('f1','n1','n4')):
                            ex=a['traces']
                            assert (ex[trace['levels'].index(k)][u]==ex[trace['levels'].index(h)][u])==(labels[u][i]==labels[u][t])
                out.append(labels)
    return dict(reader=m,order=['f1','n1','n4'],classes=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',default=Path('work'),type=Path)
    root=p.parse_args().work
    os.umask(0o077)
    for m in ('3','7'):
        store_grade(build(root,m),root/'graded'/'switches'/('joint'+m+'.json.gz'))
