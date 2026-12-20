"""Cross-check retention against exhaustive completions with shared B and O."""
import itertools
import unittest
import random
from analysis import onset_changes as c


def brute(q,p,native):
    nats=(0,3,4,7) if native else (4,7)
    ids=[i-8 if i>=8 and i-8 in nats else i for i in range(16)]
    todo=sorted({idx for idx,value in zip(ids,q+p) if value=="?"})
    events=set()
    for t in itertools.product("01",repeat=len(todo)):
        replacements=dict(zip(todo,t))
        bits="".join(replacements.get(j,val) for j,val in zip(ids,q+p))
        low,high=bits[8:12],bits[12:]
        if bits[:8]!="00110101":events.add("absent")
        elif bits[:8]==bits[8:]:events.add("retained")
        elif low[0]>=low[3] or high[0]>=high[3]:events.add("ineligible")
        elif low[2]+high[1]!="11":events.add("winner_failed")
        elif low[1]=="0":events.add("C384")
        elif high[2]=="0":events.add("M96")
        else:events.add("both")
    return events


class TestChanges(unittest.TestCase):
    def test_all_PR_strings(self):
        for t in itertools.product("01?",repeat=8):
            p="".join(t)
            for native in (True, False):
                shared=(0,3,4,7) if native else (4,7)
                q="".join(p[j] if j in shared else v for j,v in enumerate("00110101"))
                self.assertEqual(c.possibilities(q,p,native),brute(q,p,native))

    def test_both_can_change(self):
        rng=random.Random(919)
        for _ in range(230):
            native=bool(rng.randint(0,1))
            q="".join(rng.choice((x,"?",x,"?","1")) for x in "00110101")
            shared=(0,3,4,7) if native else (4,7)
            p="".join(q[j] if j in shared else rng.choice("01?") for j in range(8))
            self.assertEqual(c.possibilities(q,p,native),brute(q,p,native))

    def test_measured(self):
        data=c.analyze()
        f=data["fixed"]["score"]
        self.assertEqual(f["original"]["bounds"]["more_added"],[4,23])
        self.assertEqual(f["all"]["bounds"]["more_added"][0],0)
        self.assertEqual(data["native"]["score"]["all"]["bounds"]["more_C384"][0],4)


if __name__=="__main__":unittest.main()
