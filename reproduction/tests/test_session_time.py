"""Exercise session accounting and order balance without NumPy or a GPU."""
import unittest
from collections import Counter
from analysis import session_cost as t


def fake(i,rep,order,menu,k):
    keys=k in ('NewShort','Reserve')
    fixed=k in ('Wide','Cached')
    flip=k=='Reserve' and i%2==1
    sel={'Shared':82,'Short':164,'Balanced':0,'Wide':0,'NewShort':86,'Reserve':86,'Cached':82}
    retain=dict(features=0 if fixed else 1536*2048*2,logits=1200000 if keys else 0,
                reader=((768 if k=='Wide' else 384)+18)*36864 if fixed or k=='Reserve' else 0,
                scorer=135*2*36864 if keys else 0,
                positions=24*int(fixed or k=='Reserve')+48*int(keys))
    ns={s:(i+1)*(1+t.METHODS.index(k))*10**6 for s in t.STEPS}
    return dict(rep=rep,order=order,menu=menu,method=k,fallback=flip,visual=t.price(k,flip),
                ns=ns,total=sum(ns.values()),base=10000,peak=200000000,live=12000+sum(retain.values()),
                end=12000,selector_text=sel[k],reader_text=100-18*int(fixed or (k=='Reserve' and not flip)),
                retained=retain)


class TestTiming(unittest.TestCase):
    def test_latin(self):
        for m in t.MENUS:
            for order in (0,1):
                seen=Counter()
                for i in range(21):
                    a=t.order(i,m,order,0)
                    b=t.order(i,m,order,1)
                    self.assertEqual(a,b[::-1])
                    seen.update(enumerate(a))
                self.assertEqual(len(seen),49)
                self.assertEqual(set(seen.values()),{3})

    def test_stats(self):
        rows=[[fake(i,*item) for item in t.schedule(i)] for i in range(21)]
        z=t.report(dict(version=1,key='ctdev3',rows=rows))
        self.assertEqual((z['sessions'],z['fallback_documents']),(1176,10))
        self.assertEqual(z['menus']['ratio']['paired']['Cached-Wide']['ms']['median'],-99)
        self.assertEqual(z['menus']['one']['levels']['Shared']['ms']['median'],99)
        rows[-1][0]['live']=0
        self.assertRaises(AssertionError,t.process,rows)

    def test_reserve(self):
        u=fake(0,0,0,'ratio','Reserve')
        t.check_row(u)
        self.assertEqual(u['visual'],576)
        u['fallback']=True
        self.assertRaises(AssertionError,t.check_row,u)


if __name__=='__main__':unittest.main()

