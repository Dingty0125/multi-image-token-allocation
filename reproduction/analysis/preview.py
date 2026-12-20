"""Reconstruct native two-page choices from the two question likelihoods alone."""
from collections import Counter
import gzip
import json
import math
from .grids import DATA, load

FILE = DATA.parent / 'preview.json.gz'

def choose(pair):
    # Each mean is sum(log P(question token | previous words, page)) / length.
    # Page 0 wins a tie. The question has the same length on both pages.
    a,b = pair
    if not all(type(v) in (float,int) and math.isfinite(v) and v<=0 for v in (a,b)):
        raise ValueError('invalid log probability')
    return int(b > a)

def indices(slot):
    if type(slot) is not int or slot not in (0,1):
        raise ValueError('invalid slot')
    # Four corners, then all-on-one support and direct suppression.
    return (4,3,1,0,10,12) if slot else (4,5,7,8,9,11)

def replay(path=FILE):
    pairs = json.loads(gzip.decompress(path.read_bytes()))
    assert len(pairs)==834
    slots = [choose(row) for row in pairs]
    # The other files need never be opened to produce these choices.
    assert sum(int(a==b) for a,b in pairs)==0
    return slots

def match(slots, reader):
    src = load(DATA/(reader+'.json.gz'))
    rows = src['examples']
    assert slots == [r['slot'] for r in rows]
    return sum(s==r['annotated'] for s,r in zip(slots,rows))

def main():
    slots = replay()
    print('Decisions',len(slots),'by zero-based slot',dict(Counter(slots)))
    for path in sorted(DATA.glob('mppeval*.json.gz')):
        key = path.name.split('.')[0]
        hits = match(slots,key)
        print(key,len(slots),'choices recovered,',hits,'agree with page annotations')
if __name__=='__main__':
    main()
