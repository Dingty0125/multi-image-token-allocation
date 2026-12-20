"""A full uncompressed path and four cuts on separate single-reader calls."""
METHODS=('Dense','Raw','O','C','S')
NUM=8
OUTPUT=4

def schedule(j,rep):
    # The second pass is the reverse order of the first.
    assert j>=0 and rep in (0,1)
    q=j%len(METHODS)
    return list((METHODS[q:]+METHODS[:q])[::1-2*rep])

def shape(mode,n,full,depth):
    assert mode in METHODS and n%2==0 and 18+2*n<full and depth>2
    compact=full-n
    suffix=full-2*n-18
    if mode=='Dense':prefill=[[full] for _ in range(depth)]
    else:
        low=[full,full] if mode=='S' else [full]
        upper=[compact] if mode=='Raw' else [n+18,suffix]
        prefill=[low for _ in range(2)]+[upper for _ in range(depth-2)]
    return [s+[1]*(OUTPUT-1) for s in prefill]

def positions(mode,n,full,depth):
    history=shape(mode,n,full,depth)
    width=sum(sum(seq[:-(OUTPUT-1)]) for seq in history)
    stored=width-(full*2 if mode=='S' else 0)
    return dict(prefill=width,decode=(OUTPUT-1)*depth,cache=stored)

