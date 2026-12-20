"""Recalculate recoveries after crediting measured assignments to the other image."""
from hashlib import sha256
import json

import numpy as np
from .rate_limits import RATES, lookup
from .recovery_across import BASES, SIZES, TRIALS, SEED
from .recovery_scales import retrieve
from . import choices

FROZEN = {
    "limits/kceval3.json.gz": "1b4356bc4f23234045e59475ab28ea9a11d1201f597d36622d6bf288ee0802e4",
    "limits/kceval7.json.gz": "454538329be8ad3a071bef2b0b7f4db42a2b8591e09efb5505bf7e00c349ec02",
    "limits/kdeval3.json.gz": "0a649aa636a408552c0b1b48eecd7e561a35e8b193f2804e035a2e56d26727d4",
    "limits/kdeval7.json.gz": "246e967f8e71cd2583aa77ecc57981967e84cf221a8a196a88a17a5a71d9490d",
    "limits/kheval3.json.gz": "8a4ab83dd9888b4102aeb09f6afa720e5f7307ca7bbef96105532be5de166570",
    "limits/kheval7.json.gz": "7654a1916260649d3e1630c073b8ce04ed4ccc15680395358c384329a0d9bd3d",
    "rates/kceval3.json.gz": "4e68715cad6e813ee34fc4bd4bdf5ba58394d2c9919c94d6d065653b594cb2b8",
    "rates/kceval7.json.gz": "f26d51fcb8e18b856aafc3e53d545714c63991933f7749ac1cd69b7ef1ad5dd6",
    "rates/kdeval3.json.gz": "0a9dc45fc1ff25b41cab98f68d41b9abb1692a83477dfa8e764fef13380cc324",
    "rates/kdeval7.json.gz": "15d0b51715f85649a44c0009db7ab49951d824d25029f6b318d5f11c70044bd1",
    "rates/kheval3.json.gz": "2482d470ad7e35009be58e969308b8ec43d92a96c9ebae79938f9e45fa2a818b",
    "rates/kheval7.json.gz": "a6df17425a68b3b59342b82ed76b2105ff0fd43ede6e2ada8b3a1eead0411931",
    "receipts/rktrain3.json.gz": "d768c06fa151b013da7270a513c90638b36a983f7c0dad38da3ed615c899895f",
    "receipts/rktrain7.json.gz": "a2eaa6568493cd09aad85a532f186358eed31a161cc72790e602541625d73766",
    "cue_scores.json.gz": "333a38c840fef84d0e99641d02b9a057343469404e31d87a73558dc524e405ce",
    "preview.json.gz": "df8865ca02da8ada3f6f90eb6cb096e1f0acce8e02ff270a9ef52e027f74e84d"
}
PREVIEW = dict(kheval="pheval3", kceval="pceval3", kdeval="pages", rktrain="rktrain3")


def checked(root=choices.DATA):
    for f, expected in FROZEN.items():
        if sha256((root/f).read_bytes()).hexdigest() != expected:
            raise ValueError("file or record order changed: "+f)
    return choices.decide(root)


FLOORS = {"base": (0,), "joint": (0, 6), "all": (0, 4, 5, 6)}
TERMS = ("change", "same", "entry_exit")
TOL = 1.e-12


def project(x, free, floor):
    """Each row in B M C O M' C' O' order becomes an interval for the effective baseline."""
    assert x.shape == free.shape and x.shape[-1] == 7 and free.dtype == bool
    assert np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all()
    indices = list(FLOORS[floor])
    y = x[..., :4].copy()
    y[..., 0] = np.max(x[..., indices], axis=-1)
    lo, hi = y.copy(), y.copy()
    lo[..., 0] = np.max(np.where(free[..., indices], 0, x[..., indices]), axis=-1)
    hi[..., 0] = np.max(np.where(free[..., indices], 1, x[..., indices]), axis=-1)
    lo[..., 1:] = np.where(free[..., 1:4], 0, lo[..., 1:])
    hi[..., 1:] = np.where(free[..., 1:4], 1, hi[..., 1:])
    assert np.all(lo <= y) and np.all(y <= hi)
    return y, lo, hi


def length(a, z):
    return np.maximum(z-a, 0.)


def signed(y):
    a, m, c, o = np.moveaxis(y, -1, 0)
    return length(a, np.minimum(m, o)) - length(a, np.minimum(c, o))


def cells(y):
    a, m, c, o = np.moveaxis(y, -1, 0)
    g = length(a, o)
    both = length(a, np.minimum(np.minimum(m, c), o))
    m_only = length(np.maximum(a, c), np.minimum(m, o))
    c_only = length(np.maximum(a, m), np.minimum(c, o))
    neither = length(np.maximum(a, np.maximum(m, c)), o)
    assert np.allclose(m_only+c_only+both+neither, g, rtol=0, atol=TOL)
    h = signed(y)
    assert np.allclose(m_only-c_only, h, rtol=0, atol=TOL)
    return dict(gain=g, M_only=m_only, C_only=c_only, both=both, neither=neither, H=h)


def h_bound(lo, hi, upper):
    """The isolated labels move monotonically. Expand a favorable gain and shrink its opposite."""
    m, c = (hi[..., 1], lo[..., 2]) if upper else (lo[..., 1], hi[..., 2])
    expand = m >= c if upper else m <= c
    a = np.where(expand, lo[..., 0], hi[..., 0])
    o = np.where(expand, hi[..., 3], lo[..., 3])
    return signed(np.stack((a, m, c, o), axis=-1))


def switch_mass(u, v, direction):
    """Take passing grades from u and failing grades from v. Widths on the first axis."""
    assert direction in ("forward", "reverse")
    start, end = (0, 1) if direction == "forward" else (1, 0)
    top = np.minimum.reduce((u[0, :, 3], u[1, :, 3], u[start, :, 2], u[end, :, 1]))
    bottom = np.maximum.reduce((v[0, :, 0], v[1, :, 0], v[start, :, 1], v[end, :, 2]))
    return length(bottom, top)


def across(y, lo, hi):
    assert y.shape == lo.shape == hi.shape and y.shape[0] == 2 and y.shape[-1] == 4
    common = y.copy()
    common[:, :, 0] = np.max(y[:, :, 0], axis=0)
    common[:, :, 3] = np.min(y[:, :, 3], axis=0)
    gains = length(common[0, :, 0], common[0, :, 3])
    change = np.diff(signed(y), axis=0)[0]
    same = np.diff(signed(common), axis=0)[0]
    small, large = h_bound(lo, hi, False), h_bound(lo, hi, True)
    out = dict(common=gains, change=change, same=same, entry_exit=change-same,
               change_low=small[1]-large[0], change_high=large[1]-small[0])
    for key in ("forward", "reverse"):
        out[key] = switch_mass(y, y, key)
        out[key+"_low"] = switch_mass(lo, hi, key)
        out[key+"_high"] = switch_mass(hi, lo, key)
    assert np.all(out["forward"]+out["reverse"] <= gains+TOL)
    assert np.all(np.abs(same) <= 2*gains+TOL)
    for key in ("forward", "reverse", "change"):
        assert np.all(out[key+"_low"] <= out[key]+TOL)
        assert np.all(out[key] <= out[key+"_high"]+TOL)
    return out

def select(src, field, rate):
    idx = []
    for p in (0, 1):
        idx.append([lookup(rate, a, p) for a in "BMCO"] +
                   [lookup(rate, a, 1-p) for a in "MCO"])
        assert len(set(idx[-1])) == 7
    def matrix(fieldname):
        return np.asarray([[r[fieldname][j] for j in idx[r["slot"]]]
                           for r in src["examples"]], dtype=float)
    return matrix(field), (matrix("tie") + matrix("cap")) > 0


def compare(base, n, field, picks):
    settings, paths, series = {}, {}, {}
    signature = None
    for model in ("3", "7"):
        key = base+model
        src = retrieve(key)
        rows = src["examples"]
        choices.compare(picks[PREVIEW[base]][0], rows)
        ix = np.asarray([v["group"] for v in rows], dtype=int)
        sig = [(v["group"], v["slot"], v["annotated"]) for v in rows]
        if signature is None:
            signature = sig
        assert sig == signature and src["groups"] == n
        counts = np.bincount(ix)
        assert len(counts) == n and counts.min() > 0
        size = len(rows)
        balanced = counts.min() == counts.max()
        def means(a):
            assert a.shape == (size,)
            return np.bincount(ix, weights=a) / counts
        def aggregate(d):
            info = {k:float(means(v).mean()) for k,v in d.items()}
            info["support"] = {k:int(np.count_nonzero(means(np.abs(v))>0))
                               for k,v in d.items() if k in ("gain","M_only","C_only","common","forward","reverse")}
            if balanced:
                assert all(set(v) <= {-2.,-1.,0.,1.,2.} for v in d.values())
                info["counts"] = {k:int(v.sum()) for k,v in d.items()}
            return info
        stored = {}
        for rate in RATES:
            x, free = select(src, field, rate)
            z = dict(rows=size, groups=n, flags=int(free.sum()),
                     counted_flags=[int(a) for a in free.sum(axis=0)])
            previous = None
            for floor in FLOORS:
                y, lo, hi = stored[rate, floor] = project(x, free, floor)
                terms = cells(y)
                terms.update(H_low=h_bound(lo, hi, False), H_high=h_bound(lo, hi, True))
                if previous is not None:
                    for name in ("gain","M_only","C_only","both","neither"):
                        assert np.all(terms[name] <= previous[name]+TOL)
                    loss = previous["gain"] - terms["gain"]
                    assert np.all(np.abs(previous["H"]-terms["H"]) <= loss+TOL)
                assert np.all(terms["H_low"] <= terms["H"]+TOL)
                assert np.all(terms["H"] <= terms["H_high"]+TOL)
                z[floor] = aggregate(terms)
                previous = terms
            settings[key+"."+rate] = z
        for path, rate in (("fixed", "f1"), ("native", "n1")):
            label = key+"."+path
            z = dict(rows=size, groups=n)
            previous = None
            for floor in FLOORS:
                y, lo, hi = (np.stack(pair) for pair in zip(stored[rate, floor],
                                                             stored["n4", floor], strict=True))
                terms = across(y, lo, hi)
                if previous is not None:
                    for name in ("common","forward","reverse"):
                        assert np.all(terms[name] <= previous[name]+TOL)
                z[floor] = aggregate(terms)
                for term in TERMS:
                    series[label, floor, term] = means(terms[term])
                previous = terms
            paths[label] = z
    return settings, paths, series


def report(field):
    assert field in ("score", "exact") and TRIALS == 100000
    picks = checked()
    settings, paths, cols = {}, {}, {}
    maxima = np.zeros(TRIALS)
    for base, n, seed in zip(BASES, SIZES, np.random.SeedSequence(SEED).spawn(4), strict=True):
        values, grouped, series = compare(base, n, field, picks)
        settings.update(values)
        paths.update(grouped)
        v = np.column_stack(list(series.values()))
        assert v.shape == (n, 36)
        norm = np.linalg.norm(v-v.mean(0), axis=0)
        active = np.ptp(v, axis=0) > 1.e-14
        for j, name in enumerate(series):
            cols[name] = float(norm[j]/n) if active[j] else None
        rng = np.random.Generator(np.random.PCG64(seed))
        for i in range(0,TRIALS,1000):
            draw = rng.integers(n, size=(1000,n))+n*np.arange(1000)[:,None]
            counts = np.bincount(draw.ravel(), minlength=1000*n).reshape(1000,n)
            deviations = np.abs((counts-1.)@v)
            z = deviations[:,active]/norm[active]
            maxima[i:i+1000] = np.maximum(maxima[i:i+1000], z.max(1, initial=0.))
    assert (len(settings), len(paths), len(cols)) == (56, 16, 144)
    critical = float(np.quantile(maxima, .95, method="inverted_cdf"))
    for (label, floor, term), sd in cols.items():
        s = paths[label][floor]
        val = s[term]
        s.setdefault("intervals", {})[term] = dict(
            sd=sd, low=None if sd is None else val-critical*sd,
            high=None if sd is None else val+critical*sd)
    summary = {}
    for floor in FLOORS:
        summary[floor] = {}
        for term in TERMS:
            def separated(row):
                value = row[floor]["intervals"][term]["low"]
                return value is not None and value > TOL
            summary[floor][term] = dict(
                positive=sum(v[floor][term] > TOL for v in paths.values()),
                positive_limit=sum(separated(v) for v in paths.values()),
                nonpositive=[k for k,v in paths.items() if v[floor][term] <= TOL],
                no_positive_limit=[k for k,v in paths.items() if not separated(v)])
        summary[floor]["positive_under_flags"] = sum(
            v[floor]["change_low"] > TOL for v in paths.values())
    return dict(critical=critical, active=sum(v is not None for v in cols.values()),
                summary=summary, levels=settings, paths=paths)


def both():
    return {field:report(field) for field in ("score", "exact")}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(both(), indent=2, allow_nan=False))

