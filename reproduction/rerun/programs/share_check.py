"""Reversed execution must reproduce scores exactly. Floating diagnostics have independent tolerances."""
import math
def compare(a,b):
    def items(x):
        for i in x:
            if isinstance(i,list): yield from items(i)
            else: yield i
    def diff(key):
        vals=[abs(x-y) for x,y in zip(items(a[key]),items(b[key]),strict=True)]
        assert vals and all(math.isfinite(x) for x in vals)
        return max(vals)
    delta=diff('dose')
    peak=diff('residual')
    skip={'dose','residual'}
    valid=delta<1.e-6 and peak<1.e-6 and all(a[k]==b[k] for k in set(a)|set(b) if k not in skip)
    return bool(valid),dict(dose=delta,residual=peak)
