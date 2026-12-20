"""Release only component membership, linking identical questions across two study panels."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
from . import question_text as src
from analysis import arrival_inputs as data


def links(work,root):
    _,_,tables=src.roster(work)
    parent={}
    seen={}
    def find(x):
        while x!=parent[x]:x=parent[x]
        return x
    across=Counter()
    names=('double','triple')
    for name in names:
        ids=tables[name]
        n=data.EXPECTED[name][0]
        order=data.known.pages.link.read(data.folder(root,data.ROUTES[name]))
        assert ids['order']==order['order']
        parents=data.selectors(order,name)
        for i in range(n):parent[name,i]=(name,i)
        for g,keys in zip(parents,ids['cases'],strict=True):
            assert len(g['questions'])==len(keys)==len(set(keys))
            for k in keys:
                tag=(name,g['group'])
                earlier=seen.setdefault(k,tag)
                if earlier!=tag:across['same' if earlier[0]==name else 'other']+=1
                parent[find(tag)]=find(earlier)
    groups={}
    ids={k:[groups.setdefault(find((k,i)),len(groups)) for i in range(data.EXPECTED[k][0])] for k in names}
    print('Original components',len(parent),'connected',len(groups),'distinct questions',len(seen),across)
    return dict(links=ids,distinct=len(seen),groups=len(groups),order={k:tables[k]['order'] for k in names})


def main():
    if not __debug__:raise RuntimeError('keep checks enabled')
    p=ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--data',type=Path,default=data.DATA)
    args=p.parse_args()
    new=links(args.work,args.data)
    if not args.out.exists():
        with args.out.open('x') as q:json.dump(new,q,separators=(',',':'))
    assert new==json.loads(args.out.read_bytes())


if __name__=='__main__':main()
