"""Tests of the image-only input boundary, integer variation and page identity checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipIf
import io, json
from rerun import page_pixels as pix

try:
    import PIL.Image as image
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
except ModuleNotFoundError:image=None


class PixelBoundary(TestCase):
    def test_offsets_and_duplicates(self):
        db=Path(__file__).resolve().parents[1]/'rerun'/'inputs.json'
        assets=json.loads(db.read_bytes())['mp']['files']
        pairs=[[pix.NAMES[0],i,[str(2*i).zfill(64),str(2*i+1).zfill(64)]] for i in range(184)]
        req=dict(version=1,assets=assets,pairs=pairs)
        self.assertEqual(len(pix.verify_request(req)[pix.NAMES[0]]),184)
        pairs[0][1]=1
        with self.assertRaises(AssertionError):pix.verify_request(req)
        pairs[0][1]=0
        pairs[1][2]=pairs[0][2][::-1]
        pix.verify_request(req)
        pairs[1][2]=pairs[0][2]
        with self.assertRaises(AssertionError):pix.verify_request(req)
        pairs[1][2]=pairs[0][2][::-1]
        with self.assertRaises(AssertionError):pix.verify_request(dict(req,answer=0))
        assets[pix.NAMES[-1]]['size']+=1
        with self.assertRaises(AssertionError):pix.verify_request(req)


@skipIf(image is None,'Image and Parquet packages required')
class AdjacentPixels(TestCase):
    def test_integer_axes(self):
        z=np.array([[0,255,255],[255,0,128]],dtype=np.uint8)
        self.assertEqual(pix.variation(image.fromarray(z)),[255*2+128,255*2+127])
        self.assertEqual(pix.variation(image.fromarray(z.T)),[255*2+127,255*2+128])
        self.assertEqual(pix.variation(image.fromarray(255-z)),pix.variation(image.fromarray(z)))

    def test_constant_canvas(self):
        with io.BytesIO() as f:
            image.new('RGB',(3,4),'white').save(f,format='PNG')
            self.assertEqual(pix.measure(f.getvalue())['axes'],[0,0])
        with io.BytesIO() as f:
            image.new('L',(3,2),0).save(f,format='PNG')
            self.assertEqual(pix.measure(f.getvalue())['axes'],[0,2*255*672])

    def test_project_only_images(self):
        with TemporaryDirectory() as td:
            path=Path(td)/'fixture.parquet'
            data={key:[dict(bytes=f'{i}-{k}'.encode()) for i in range(23)]
                  for k,key in enumerate(pix.COLUMNS)}
            data['excluded']=['ignore']*23
            pq.write_table(pa.Table.from_pydict(data),path,row_group_size=7)
            wanted=[0,4,9,14,22]
            self.assertEqual(list(pix.fetch(path,wanted)),
                             [(i,[f'{i}-{k}'.encode() for k in (0,1)]) for i in wanted])
