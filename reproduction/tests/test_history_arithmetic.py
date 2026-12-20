"""Offline controls for the protected reader call ledger and dependency order."""
import unittest
from copy import deepcopy
from pathlib import Path
from rerun import jobs,acc_check as a


def synthetic(n,steps):
    def output():return dict(answers=[dict(generated=steps)])
    def alternative():return dict(output=output())
    def batch(size):return dict(reverse=output(),single=[alternative() for _ in range(size)])
    def native():return dict(split=output(),math=alternative(),default=alternative())
    events=dict(controls=[batch(size) for size in [24,24,20]],
                native=[native() for _ in range(3)],replay=[dict(calls=steps+1) for _ in range(3)])
    grids=dict(answers=[[output() for _ in range(3)] for _ in range(n)])
    return dict(frames=[[grids]],controls=[[events]])


class Arithmetic(unittest.TestCase):
    def test_measurement_only(self):
        record=synthetic(4,6)
        record.update(controls=[],reader_calls=3+4*3*6)
        self.assertEqual(a.count_forwards(record),75)
        record['reader_calls']+=1
        with self.assertRaises(AssertionError):a.count_forwards(record)

    def test_reference(self):
        r=synthetic(2,2)
        r['reader_calls']=214
        self.assertEqual(a.count_forwards(r),214)
        for k in ('replay','native','controls'):
            changed=deepcopy(r)
            changed['controls'][0][0][k].pop()
            with self.assertRaises((AssertionError,ValueError)):a.count_forwards(changed)

    def test_programs(self):
        self.assertNotIn('tailtrain3',jobs.registry())
        for i,key in enumerate(a.KEYS):
            tasks=jobs.plan([key])
            self.assertEqual([q.key for q in tasks if q.program=='accum_run'],list(a.KEYS[:i+1]))
            self.assertNotIn('tail_run',{v.program for v in tasks})
            self.assertEqual(tasks[-1].command()[-2:],['--source','rk'+key[3:]])
        with self.assertRaisesRegex(ValueError,'closed'):
            jobs.execute(jobs.plan(['tailsm7']),Path('unused'))
