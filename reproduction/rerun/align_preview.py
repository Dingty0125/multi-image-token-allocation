"""Certify anonymous preview files from the linked raw request records."""
from argparse import ArgumentParser
from pathlib import Path
from analysis import checked_preview as linked
from . import preview,execution,repeats
from .score import store_grade


def align(root,output):
    if not __debug__:
        raise RuntimeError('enable assertions for input checks')
    decisions,grades,_=preview.generate(root,'pweval3')
    single,_=execution.generate(root,'paeval3')
    timing,_=execution.generate(root,'ptdev3')
    collisions=repeats.reconstruct(root)
    items=(decisions,grades['3'],grades['7'],single,timing,collisions)
    assert len(single['rows'])==len(decisions['examples'])==collisions['records']==834
    for c,g,f in zip(decisions['examples'],grades['3']['examples'],single['rows'],strict=True):
        assert c['group']==g['group']==f['group']
        s,l=c['small'],c['large']
        anchors=[7,5+s,14,12+s,5+l,21,19+s,12+l]
        for key in ('score','exact','cap','tie'):
            assert f['prior'][key][:-1]==[g[key][j] for j in anchors]
    code={}
    for name,obj in zip(linked.FILES,items,strict=True):
        # Compare every field and the full ordering before creating a joint record.
        if linked.read(output/name)!=obj:
            raise ValueError('archive rows do not match raw joins for '+name)
        code[name]=linked.digest(obj)
    result=dict(version=1,ordered=code)
    store_grade(result,output/linked.SEAL)
    if linked.check(output)!=result:
        raise ValueError('joint record changed after export')
    return result


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=Path('work'))
    opts=parser.parse_args()
    out=align(opts.work,opts.work/'graded')
    print('Verified raw input alignment and grouped export',len(out['ordered']),'files')

