"""The three fixed-mask switches can share questions."""
import unittest
from analysis import chart_switches


class Switches(unittest.TestCase):
    def test_overlap(self):
        x=chart_switches.report()
        for name,left,right,union,common in [('score',[23,20,25],[0,0,0],43,9),
                                              ('exact',[21,21,24],[1,1,0],41,9)]:
            a=x[name]['second_to_first']
            b=x[name]['first_to_second']
            self.assertEqual([a['counts'][k] for k in 'DEV'],left)
            self.assertEqual([b['counts'][k] for k in 'DEV'],right)
            self.assertEqual((a['union'],a['intersection']),(union,common))
        self.assertEqual(x['score']['controlled'],dict(before=496,after=531,added=47,lost=12))
        self.assertEqual(x['score']['ordinary'],dict(before=496,after=530,added=46,lost=12))


if __name__=='__main__':
    unittest.main()
