"""After the full long-answer audit, retain only per-recipient nonvisual prompt lengths."""
import argparse,json
from pathlib import Path
from analysis import document_answers as qa


def prepare(work,root):
    obj,table,draw = qa.read(root)
    assert table['mode']=='full'
    v = {}
    i = 0
    for k in qa.design.PANELS:
        qa.panel(obj,table,draw,k)
        v[k] = []
        for t in table[k]:
            r = json.loads((work/'laeval3'/f'{i:04d}.json').read_bytes())
            assert r['panel']==k and r['input']==t['file'] and i==r['id'] and r['cells']==t['cells']
            i += 1
            n = len(t['cells'])
            lengths = {}
            slots = [[] for _ in range(n)]
            for p in r['pages']:
                for b in p['records']:
                    j = b['index']
                    value = b['record']['words']+21
                    assert type(value) is int and value>21
                    assert lengths.setdefault(j,value)==value
                    slots[j].append(p['slot'])
            assert slots==r['cells'] and sorted(lengths)==list(range(n))
            v[k].append(dict(file=t['file'],text=[lengths[j] for j in range(n)]))
    assert i==519
    return v


def main():
    if not __debug__:raise RuntimeError('keep checks enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('data',type=Path,help='folder containing the physical and answer tables')
    args = p.parse_args()
    obj = prepare(args.work,args.data)
    dest = args.data/'order-lengths.json'
    if not dest.exists():
        with dest.open('x') as f:json.dump(obj,f,separators=(',',':'))
    assert obj==json.loads(dest.read_bytes())
    print('Verified all prompt lengths in',dest)


if __name__=='__main__':main()
