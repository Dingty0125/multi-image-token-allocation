"""The portable suffix report fixes a calibrated setting before looking at the evaluation rows."""
from io import StringIO
import csv
import unittest
import prefix_menu as m


def sample():
    def row(group,x,neg,values,reference=1,other=1):
        stage="calibrate" if group=="A" else "evaluate"
        word="without" if neg else "with"
        return stage,group,str(x),word,reference,other,*(int(q in values) for q in m.MASS)
    return [row("A",1,0,[72,252]),row("A",2,1,[216,252]),
            row("A",3,0,[72,144],0),row("A",4,1,[72],0),
            row("B",5,0,[252,279]),row("B",6,1,[0]),row("B",7,0,[],1,0),
            row("C",8,1,[144,252]),row("C",9,0,[72])]


class Menu(unittest.TestCase):
    def test_decisions(self):
        rows=sample()
        q=m.report(rows)
        self.assertEqual(q["selected"],dict(keep=252,total=72,with_cue=72,without_cue=216))
        z=q["evaluation"]
        self.assertEqual((z["requests"],z["groups"],z["gains"]),(5,2,4))
        self.assertEqual(z["scores"]["maximum"],dict(hits=4,kept=3,miss=1,rescued=2,forfeit=0))
        self.assertEqual(z["scores"]["polarity"],dict(hits=1,kept=1,miss=3,rescued=1,forfeit=1))
        other=rows[:4]+[(*r[:4],*(1-i for i in r[4:])) for r in rows[4:]]
        self.assertEqual(m.report(other)["selected"],q["selected"])
        self.assertEqual(m.report(list(reversed(rows))),q)

    def test_csv(self):
        rows=sample()
        stream=StringIO()
        csv.writer(stream).writerows([m.HEADER,*rows])
        recovered=m.read(StringIO(stream.getvalue()))
        self.assertEqual(rows,recovered)
        with self.assertRaises(ValueError):m.read(StringIO(stream.getvalue().replace("s252","s101")))
        with self.assertRaises(ValueError):m.report(rows+[rows[-1]])
        with self.assertRaises(ValueError):m.calibrate(rows)
        with self.assertRaises(ValueError):m.report(rows[:4])
        with self.assertRaises(ValueError):m.report(rows[:1]+rows[4:])
        value=rows[:]
        value[5]=(value[5][0],"A",*value[5][2:])
        with self.assertRaises(ValueError):m.report(value)
        with self.assertRaises(ValueError):m.report([(*rows[0][:-1],-1),*rows[1:]])


if __name__=="__main__":unittest.main()
