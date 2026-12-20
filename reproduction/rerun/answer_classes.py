"""Within-request equality only. Never export answers or generated token IDs."""
from argparse import ArgumentParser
import os
from pathlib import Path
from .joint_traces import read,item,store_grade,rerun,original,src


def classes(values):
    d={}
    return [d.setdefault(t,len(d)) for t in values]


def build(root,m):
    assert __debug__ and m in ('3','7')
    old='rktrain'+m
    new='skytrain'+m
    first=original.generate(root,old)['vectors']
    later=rerun.generate(root,new)['examples']
    keys=sorted((read(item(root,old,i))['key'],i) for i in range(186))
    assert len(set(k for k,i in keys))==186
    loc,orig=rerun.indexes()
    order=(dict(zip(src.strength.overlap(),orig,strict=True)),dict(zip(src.strength.columns(),loc,strict=True)))
    data=[]
    for group,(key,i) in enumerate(keys):
        raw=[read(item(root,name,i)) for name in (old,new)]
        assert raw[0]['key']==raw[1]['key']==key
        for f in range(2):
            for z in range(4):
                a=first[len(data)]
                b=later[len(data)]
                assert all(a[k]==b[k] for k in ('group','display','prompt','slot'))
                assert (group,f,z)==(a['group'],a['display'],a['prompt'])
                suffix='14.'+str(a['slot'])
                ids=[v+'.'+(q if q=='B' else q+suffix) for v in ('f1','n1','n4') for q in 'BMCO']
                observed=[]
                recorded=[]
                for run in range(2):
                    values=raw[run]['galleries'][f]['levels']
                    for name in ids:
                        stage,index=order[run][name]
                        row=values[stage]['answers'][z]['outputs'][index]
                        observed.append((row['pred'],row['generated'],row['capped']))
                        if run:
                            recorded.append(tuple(row['tokens']))
                        else:assert 'tokens' not in row
                data.append([classes(observed),classes(recorded)])
    assert len(data)==len(first)==len(later)==1488
    return dict(reader=m,order=['f1','n1','n4'],arms='BMCO',labels=data)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--work',default=Path('work'),type=Path)
    folder=p.parse_args().work
    os.umask(0o077)
    for reader in ('3','7'):
        store_grade(build(folder,reader),folder/'graded'/'switches'/('outputs'+reader+'.json.gz'))
