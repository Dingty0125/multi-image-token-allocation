"""A two-image intervention in 8 visible locations. Run from the repository root with python -m example.four."""
from controls import four_conditions, key_offsets
import math

def main():
    for name,(actual,nominal) in four_conditions((4,4),(7,1)).items():
        # Image delimiters and ordinary words have source -1.
        source = [-1]+[0]*actual[0]+[-1]+[1]*actual[1]+[-1]
        offsets = key_offsets(source,nominal)
        values = [sum(math.exp(x) for x,s in zip(offsets,source) if s==j) for j in range(2)]
        assert all(abs(u-v)<1e-10 for u,v in zip(values,nominal))
        print(name,'positions',actual,'nominal sums',tuple(round(a,6) for a in values))
if __name__=='__main__':
    main()
