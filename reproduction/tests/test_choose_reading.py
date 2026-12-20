"""Check policy comparisons independently, including partial credit and unchanged anchors."""
from fractions import Fraction as F
from io import StringIO
from itertools import product
import unittest
import choose_reading as chooser


class Decisions(unittest.TestCase):
    def test_credit(self):
        for b,x,o in product((F(0),F(1,4),F(1,2),F(3,4),F(1)),repeat=3):
            row=(b,0,0,0,0,x,0,o)
            ref=chooser.compare([(row,None)],F(5,2))
            thresholds=[tuple(int(4*y>=t) for y in row) for t in range(1,5)]
            binary=chooser.compare([(v,None) for v in thresholds],F(5,2))
            self.assertEqual(binary["intervals"],ref["intervals"])
            self.assertEqual(binary["highest"],ref["highest"])
            for arm,stats in ref["settings"].items():
                for key,total in stats.items():
                    self.assertEqual(4*total,binary["settings"][arm][key])

    def test_tie(self):
        rows=[((0,0,0,0,0,0,0,1),None),((0,0,0,0,0,1,0,0),None)]
        self.assertEqual(chooser.compare(rows,1)["highest"],["101","111"])
        r=chooser.compare(rows,F(11,10))
        self.assertEqual(r["highest"],["111"])
        self.assertEqual(r["intervals"],{"101":["1","1"],"111":["1",None]})
        self.assertNotIn("marked_intervals",r)
        with self.assertRaises(ValueError):chooser.compare(rows,F(9,10))

    def test_display(self):
        rows=[((0,0,0,0,0,0,0,1),None),((0,0,0,0,0,1,0,0),None)]
        txt=chooser.render(chooser.compare(rows,1))
        self.assertIn("101 [1, 1]",txt)
        self.assertIn("111 [1, infinity)",txt)
        self.assertIn("101, 111",txt)
        self.assertNotIn("every allowed",txt)
        partial=[((0,0,0,0,0,F(2,3),0,1),None)]
        lines=chooser.render(chooser.compare(partial,F(7,4))).splitlines()
        self.assertIn(["101","2/3","2/3","0","1/3","0","7/6","-7/12"],[r.split() for r in lines])
        varied=[((1,)*8,(1,)*8)]
        txt=chooser.render(chooser.compare(varied,3))
        self.assertIn("Leaders under every allowed regrading   none",txt)
        self.assertIn("Every allowed regrading (ties included)   none",txt)

    def test_csv(self):
        text=",".join(chooser.FULL)+"\n"
        line="A,r1,288,0,.5,0,0,0,0.7,0,1\n"
        def outcome(s):
            return chooser.compare(((r,None) for *_,r in chooser.full_file(StringIO(text+s))),2)
        self.assertEqual(outcome(line)["settings"]["101"]["score"],F(7,5))
        for bad in ("",line+line,line.replace("0.7","NaN"),line.replace("0.7","1.2"),
                    line.replace("0.7",""),line+line.replace("r1,288","r2,144")):
            with self.assertRaises(ValueError):outcome(bad)


if __name__=="__main__":
    unittest.main()
