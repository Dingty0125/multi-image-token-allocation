"""Render the visible PDF page to RGB using the intrinsic rotation. Never read PDF text."""
from hashlib import sha256
import math
from PIL import Image,ImageOps
from document_source import load


def physical(raw):
    import pymupdf as mu
    assert mu.__version__=='2.2'
    assert raw[:1024].find(b'%PDF-')>=0
    with mu.open(stream=raw,filetype='pdf') as doc:
        if doc.needs_pass:assert doc.authenticate('')
        assert 1<=doc.page_count<=2000
        for i,page in enumerate(doc):
            assert page.number==i
            rect=page.rect
            assert 0<rect.width<=50000 and 0<rect.height<=50000
            scale=min(1344/rect.width,1792/rect.height)
            pix=page.get_pixmap(matrix=mu.Matrix(scale,scale),colorspace=mu.csRGB,alpha=False,annots=True)
            assert pix.n==3 and 0<pix.width<=1346 and 0<pix.height<=1794
            image=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            yield ImageOps.pad(image,(672,896),method=Image.Resampling.BICUBIC,color='white',centering=(.5,.5))
        assert i+1==doc.page_count


def describe(image):
    assert image.mode=='RGB' and image.size==(672,896)
    key=sha256(image.tobytes()).hexdigest()
    blank=all(low==high for low,high in image.getextrema())
    return [key,blank]


def inspect(job):
    path,i=job
    b=load(path,i)
    return dict(index=i,sha=sha256(b).hexdigest(),size=len(b),
                pages=[describe(im) for im in physical(b)])
