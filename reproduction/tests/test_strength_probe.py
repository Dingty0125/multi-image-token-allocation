import unittest
from pathlib import Path
import json
import tempfile
from rerun.diagnose_strength import summarize,decode,command,PATHS


class Development(unittest.TestCase):
    def data(self):
        return [dict(f=d,j=j,k=k,data={name:[[1.]*9,[0]*9] for name in PATHS})
                for d in [0,1] for j in range(4) for k in [96,384]]

    def test_first_choices(self):
        cells=self.data()
        cells[3]['data']['split-direct'][0][2]=.987
        cells[8]['data']['split-direct'][1][5]=1
        out=summarize(cells)
        self.assertEqual(out['split-direct'],dict(count=144,minimum=.987,different=1,
                                                  below=[[.987,0,0,384,1,2]]))
        self.assertEqual(out['split-math']['minimum'],1.)
        with self.assertRaises(ValueError):
            summarize(cells[:-1]+[cells[0]])
        cells[0]['data']['split-nine'][0][5]=float('nan')
        with self.assertRaises(ValueError):
            summarize(cells)

    def test_truncated(self):
        with tempfile.TemporaryDirectory() as name:
            f=Path(name)/'diagnostic.log'
            rows=self.data()
            f.write_text(''.join(json.dumps(v)+'\n' for v in rows))
            with self.assertRaises(ValueError):
                decode(f)
            f.write_text(f.read_text()+'DONE\n')
            self.assertEqual(rows,decode(f))

    def test_distinct_paths(self):
        args=command('original')
        self.assertEqual(args[0],'strength_run.py')
        self.assertEqual(args[args.index('--out')+1],'skysm7_original')
        self.assertEqual(args[args.index('--source')+1],'rksm7')
        self.assertIn('--smoke',args)
        self.assertEqual(command('probe'),['strength_probe7b.py'])

