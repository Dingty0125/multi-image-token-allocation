"""Compare the integrated decomposition with direct binary grades at each threshold."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import unittest

from gain_exchange import summarize
from switch_effects import full


def witness(rows):
    groups=Counter(t[0] for t in rows)
    result={}
    for label in ("QP","PQ"):
        totals=Counter()
        for row in rows:
            w=F(100,len(groups)*groups[row[0]])
            for t in range(1,5):
                b,q,z,p,r,h,s,o=[4*F(x)>=t for x in row[3:]]
                old=o and not b
                new=h and not b if label=="QP" else o and not z
                m,c=(q,r) if label=="QP" else (p,s)
                bins={"ordinary":old,"fixed":new,"kept":old and new,
                      "lost":old and not new,"added":new and not old}
                for name,yes in bins.items():
                    if not yes:continue
                    for key,v in [("gain",1),("M_only",m and not c),("C_only",c and not m),("net",m-c)]:
                        for unit,u in (("mass",F(1)),("points",w)):
                            totals[unit,name,key]+=v*u/4
        result[label]=totals
    return result


class TestExchange(unittest.TestCase):
    def compare(self,rows):
        data=summarize(full(rows))
        check=witness(rows)
        for pairing,right in check.items():
            for unit,measures in data[pairing].items():
                for name,cell in measures.items():
                    for key,x in cell.items():self.assertEqual(x,right[unit,name,key])

    def test_binary(self):
        for v in product("01",repeat=8):
            self.compare([("g","r",8,*v)])

    def test_unequal_and_partial(self):
        records=[("a","1",8,0.25,1,0,0.75,0.5,1,0,0.75),
                 ("b","2",8,0,0,0.5,0.75,0.75,0.25,1,0.75),
                 ("b","3",8,0.5,0.75,0,1,0.25,0.75,0,0.25)]
        self.compare(records)

    def test_no_data(self):
        with self.assertRaises(ValueError):summarize([])


if __name__=="__main__":unittest.main()
