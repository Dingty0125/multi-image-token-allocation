"""Find all distinct ordinary inputs across hidden adjacent transpositions."""
from neighbor_design import K,N,T,KSET,sorted_ids

POLICIES=('00','01','10','11')
CHECK_WIDTHS=(96,192,287,288,289,384)


def cuts(sides):
    assert len(sides)==2 and set(sides)<={0,1}
    locations=[(s,k if s==T else K-k) for s,k in zip(sides,KSET,strict=True)]
    assert len(set(locations))==2
    return locations


def active(sides):
    out={}
    for bit,(s,r) in enumerate(cuts(sides)):
        for size in range(N+1):
            pair=(size,r) if s else (r,size)
            out.setdefault(pair,[]).append(bit)
    assert len(out)==2*(N+1)-int(sides[0]!=sides[1])
    return out


def groups(observed):
    out={}
    for name in POLICIES:
        key=tuple(name[k] for k in observed)
        out.setdefault(key,[]).append(name)
    assert len(out)==2**len(observed)
    return list(out.values())


def choices(variants,counts,flip,reps):
    return [sorted_ids([r[:n] for r,n in zip(variants[t],counts,strict=True)],flip) for t in reps]


def folder(variants,counts,flip,observed):
    order=groups(observed)
    reps=[v[0] for v in order]
    inputs=choices(variants,counts,flip,reps)
    allmasks=choices(variants,counts,flip,POLICIES)
    assert {tuple(x) for x in allmasks}=={tuple(x) for x in inputs}
    assert len({tuple(x) for x in inputs})==len(reps)
    for i,arm in enumerate(order):
        for k in arm:
            assert allmasks[POLICIES.index(k)]==inputs[i]
    assert all(len(row)==sum(counts) for row in inputs)
    return reps,inputs


def challenge(counts,observed):
    return len(observed)==2 or sum(counts) in CHECK_WIDTHS
