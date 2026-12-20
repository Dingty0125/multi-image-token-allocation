"""Two layers of uniform base attention, with a linear answer score.

Here "uniform" refers to the base logits only. The first layer writes an opener
average to gated site channels. The second reads the previous layer's outputs.
Verify the algebra over integer widths and compare the photo construction with
a direct evaluation at every token, using rational arithmetic throughout.
"""
from fractions import Fraction as F
import json

from .onset_exact import explicit


def response(k, s, onset):
    assert 0 < k and 0 < s and onset in ("P", "Q")
    a = F(s, k) if onset == "P" else F(1)
    return F(s, k) * sum(1/(1+a*j) for j in range(1, k+1))


def classifier(lo, hi):
    """Return slope and intercept of the two-midpoint threshold."""
    assert 0 < lo < hi
    def target(s):
        return (response(lo, s, "P")+response(hi, s, "P"))/2
    x, y = target(lo), target(hi)
    slope = (y-x)/(hi-lo)
    return slope, x-slope*lo


def table(K, lo, hi, line, direct=False):
    assert 0 < lo < hi < K
    slope, bias = line
    out = {}
    for onset in ("P", "Q"):
        rows = []
        for k in (lo, hi):
            for s in (lo, hi):
                value = response(k, s, onset)
                if direct:
                    evaluated, _ = explicit(k, s, K, K, onset)
                    assert evaluated*(K+5) == value
                rows.append(value - (slope*s+bias))
        assert all(rows)
        out[onset] = rows
    assert out["P"][0] == out["Q"][0] and out["P"][3] == out["Q"][3]
    for onset, target in (("P","0011"), ("Q","0101")):
        assert "".join(str(int(x>0)) for x in out[onset]) == target
    return out


def analyze():
    # These checks illustrate the all-integers argument in the paper.
    for s in range(1, 33):
        for k in range(1, 33):
            p,q = (response(j, s, "P") for j in (k,k+1))
            # By convex interpolation of 1/(1+s*x) at the two adjacent finer nodes.
            assert p <= (1-F(1,k*k))*q + F(s,(1+s)*k*k) < q
            assert response(k, s, "Q") > response(k+1, s, "Q")
    pairs = 0
    for hi in range(2, 33):
        for lo in range(1, hi):
            table(hi+1, lo, hi, classifier(lo, hi))
            pairs += 1
    lo, hi, K = 144, 252, 288
    table(K, lo, hi, classifier(lo, hi), direct=True)
    # A particularly simple linear score at the photo quotas.
    score = table(K, lo, hi, (F(1,K), F(33,8)), direct=True)
    margin = min(abs(v) for row in score.values() for v in row)
    assert margin > F(1,16)
    return dict(K=K, T=K, low=lo, high=hi, order="BMCO", checked_pairs=pairs,
                slope="1/288", intercept="33/8", margin=float(margin),
                scores={p:list(map(float,row)) for p,row in score.items()},
                answers={p:"".join(str(int(v>0)) for v in row) for p,row in score.items()})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(analyze(), sort_keys=True, indent=2))
