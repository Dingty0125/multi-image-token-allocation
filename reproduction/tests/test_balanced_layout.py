"""Layout and trace acceptance tests without access to GPU results."""
import unittest

try:
    import numpy as np
    from rerun.balanced import EXTRA,layout
    from rerun.balanced_compare import delta
    from rerun.score import plan,check_modules
except ModuleNotFoundError as err:
    if err.name!='numpy':raise
    np=None


def trace(n,cap,tie=False):
    tok=[3]*(n-1)+[3 if cap else 5]
    row=dict(tokens=tok,capped=cap,margin=.25,gaps=[.25]*n,pred='test',
             generated=n,top=[[i,9] for i in tok])
    if tie:
        row['gaps'][-1]=0.
        row['top'][-1]=[8,7]
    return row


@unittest.skipIf(np is None,'requires numpy')
class Retained(unittest.TestCase):
    def test_stop_at_cap(self):
        for cap in (True,False):
            x=trace(32,cap,True)
            layout.trace(x,[5])
            x['capped']=not cap
            with self.assertRaises(AssertionError):layout.trace(x,[5])
        with self.assertRaises(AssertionError):layout.trace(trace(31,True),[5])
        for f,v in [('gaps',[.5,1]),('top',[[3,4],[4,5]]),('gaps',[.25,float('nan')]),
                    ('tokens',[5,5]),('tokens',[3,4])]:
            x=trace(2,False);x[f]=v
            with self.assertRaises(AssertionError):layout.trace(x,[5])

    def test_overlap(self):
        old=trace(3,False)
        new=trace(4,False)
        old['pred']='none'
        new['pred']='test'
        f=delta(old,new,['test'],[5])
        g=delta(new,old,['test'],[5])
        self.assertEqual(f['score_up'],g['score_down'])
        self.assertEqual(f['score_up'],1)
        self.assertEqual(f['tokens'],f['length'])
        self.assertEqual(f['text'],g['text'])
        self.assertEqual(f['exact_up'],1)
        self.assertEqual(f['first_token'],0)

    def test_spatial(self):
        seq=layout.tiled()
        self.assertEqual(len(seq),405)
        self.assertEqual(seq[:5],tuple(40+j*81 for j in range(5)))
        self.assertEqual(len(EXTRA),22)
        self.assertEqual(min(EXTRA),0)
        self.assertEqual(max(EXTRA),192)

    def test_links(self):
        check_modules()
        jobs=plan(['bpeval'+m for m in '37s'])
        keys=[j.key for j in jobs]
        self.assertEqual(len(keys),len(set(keys)))
        for m in '37s':
            for idx in '37s':
                self.assertLess(keys.index('bpsm'+idx),keys.index('bpeval'+m))
            for tag in ['sm','eval']:
                task=jobs[keys.index('bp'+tag+m)]
                self.assertEqual(task.program,'balanced_run')
                self.assertEqual(task.options[-1],'mpp'+tag+m)
                self.assertEqual(task.blocks,1 if tag=='sm' else 173)
                self.assertTrue({'mpp'+tag+'3','pw'+tag+'3','mpp'+tag+m}<=set(task.requires))


if __name__=='__main__':unittest.main()
