"""Question-only grouping effects. The locked schedules use neither choices nor responses."""
from collections import Counter
from math import fsum
from pathlib import Path
import argparse
import json
import numpy as np

from . import question_groups as q, arrival_inputs as data, arrival_intervals as ci
from . import arrival_stats as stats, pairing_range as pairing, proxy_stress as proxy
from .arrival_policy import CELLS, PAGES
from .balanced_policy import check, weight
from .orientation import near
from .pairing_bounds import FIXED, PARTITIONS

LAWS = q.LAWS
CONTRAST = ('Near-Far', 'Near-Uniform')
MODELS = ('3.E','3.10','3.11','7.E','7.10','7.11','joint.ratio','joint.one','bank')
SEED = 261339


def edges(plan):
    n, den, s = plan['n'], plan['denominator'], plan['singleton']
    result = {}
    for name in LAWS:
        mat = np.asarray(plan['numerators'][name], dtype=np.int64)
        assert np.all(mat == mat.T) and np.all(np.diag(mat) == 0)
        assert np.all(mat.sum(1) == den-s) and mat.min() >= 0
        # The diagonal is the recipient's own long choice when first.
        # Each entry is multiplied by 2*den. Singletons will use the short choice.
        a = mat+(den-s)*np.eye(n, dtype=np.int64)
        assert np.all(a.sum(1) == 2*(den-s)) and np.all(a.sum(0) == 2*(den-s))
        result[name] = a
    return result


def matching(plan):
    assert plan['n'] == 4
    result = {}
    for name in LAWS:
        a = plan['numerators'][name]
        p = {}
        for k, ((i,j),(r,s)) in zip(FIXED, PARTITIONS, strict=True):
            assert a[i][j] == a[r][s]
            p[k] = a[i][j]/plan['denominator']
        near(fsum(p.values()), 1.)
        result[name] = p
    return result


def explain(y, laws, levels):
    """Input y has dimensions metric, display, recipient, supplier (including the recipient)."""
    assert y.shape == (4,2,4,4)
    part = np.stack([sum(y[:,:,i,j] for pair in pairs for i in pair for j in pair).mean(1)/8
                     for pairs in PARTITIONS])
    for name, probs in laws.items():
        near(levels[name], np.asarray(list(probs.values())) @ part)
    out = {}
    for label in CONTRAST:
        a,b = label.split('-')
        h,m,t = [laws[a][k]-laws[b][k] for k in FIXED]
        source = h*(part[0]-(part[1]+part[2])/2)
        within = .5*(m-t)*(part[1]-part[2])
        near(source+within, levels[a]-levels[b])
        out[label+'.source'] = source
        out[label+'.within'] = within
    return out


def total_variation(prob, label):
    a,b = label.split('-')
    delta = prob[a]-prob[b]
    assert delta.ndim == 3
    near(delta.sum(-1), 0.)
    tv = np.abs(delta).sum(-1)*.5
    assert tv.max() <= .5+1.e-12
    return float(tv.mean()), float((tv > 1.e-12).mean())


def events(plan, choices, small, pages, constructed):
    """Per-request allocation distributions. Overlay page choices only after grouping."""
    den, n, solo = plan['denominator'], plan['n'], plan['singleton']
    d = len(choices)
    assert (d == 2) == constructed
    long, short = np.array(choices), np.array(small)
    assert long.shape == short.shape == (d,n)
    eye = np.eye(pages, dtype=np.int64)
    eligible = n-n%2
    prob = {}
    fields = dict(varied=int(plan['varied']), four_input=int(n >= 4), in_block=4*(n//4)/n,
                  long_supplier=eligible/(2*n), singleton=(n%2)/n)
    for law, mat in edges(plan).items():
        slot = mat@eye[long] + 2*solo*eye[short]
        assert np.all(slot.sum(-1) == 2*den)
        # Within each display, every long choice gets exactly the same expected weight.
        assert np.all(slot.sum(1) == 2*(den-solo)*eye[long].sum(1)+2*solo*eye[short].sum(1))
        prob[law] = slot/(2*den)
        own_diff = long[:,:,None] != long[:,None,:]
        fields[law+'.disagree'] = float((own_diff*mat).sum()/(den*d*eligible))
    if constructed:
        for k,row in matching(plan).items():
            fields.update({k+'.'+v: p for v,p in row.items()})
    for label in CONTRAST:
        tv,changed = total_variation(prob, label)
        fields[label+'.page_tv'] = tv
        fields[label+'.changed'] = changed
        if n < 4 or not plan['varied']:
            assert tv == changed == 0
    # A random partner has the same distribution whether or not complete blocks are used.
    comp = solo/den*eye[short]+(1-solo/den)*.5*(eye[long]+(eye[long].sum(1,keepdims=True)-eye[long])/(n-1))
    near(comp, prob['Uniform'])
    return prob, fields


def evaluate(x, prob, plan, fixed=None):
    """Combine identical physical calls before moving any uncertain response."""
    assert x.ndim == 5 and x.shape[0] == 4 and x.shape[-1] == 5
    _,d,n,a,_ = x.shape
    assert n == plan['n']
    assert all(v.shape == (d,n,a) for v in prob.values())
    levels = {}
    for key, p in prob.items():
        near(p.sum(-1), 1.)
        assert 0 <= p.min() and p.max() <= 1
        levels[key] = (x[...,0]*p).sum((1,2,3))/(n*d)
    bands = []
    for label in CONTRAST:
        first, second = label.split('-')
        delta = prob[first]-prob[second]
        values = weight(delta, x).sum((1,2,3))/(n*d)
        near(values[:,0], levels[first]-levels[second])
        assert np.max(np.abs(values)) <= total_variation(prob, label)[0]+1.e-12
        bands.append(values)
    if fixed is not None:
        levels.update(explain(fixed, matching(plan), levels))
    return {k: {term: float(a[j]) for term,a in levels.items()} for j,k in enumerate(stats.METRICS)}, check(np.stack(bands,axis=1))


def basic(panel, views, frozen):
    m = PAGES[panel]
    for (meta, reads),plan in zip(pairing.cases(panel, views), frozen['blocks'], strict=True):
        n = meta['n']
        assert n == plan['n']
        if n == 1:
            continue
        long, short = reads[CELLS[0]][-2:]
        p, diag = events(plan,long,short,m,panel=='window')
        row = dict(meta=meta, assignment=diag, outcomes={})
        for c, (grades,lengths,selector,prompt,u,v) in reads.items():
            assert (u,v) == (long,short)
            x = grades[:,:,:,:m,:]
            fixed = None
            if panel == 'window':
                fixed = np.stack([x[:,r,:,:,0][:,:,long[r]] for r in (0,1)],axis=1)
            levels,bands = evaluate(x,p,plan,fixed)
            fees = {k:dict(generated=float((lengths[:,:,:m]*probs).sum()/len(long)),
                          reader_text=float(prompt.sum()/len(long)), selector_text=float(selector.mean()*(n//2+n%2)),
                          selector_calls=n//2+n%2, selector_rows=m*(n//2+n%2), ranking_calls=0,
                          reader_visual=n*384, selector_visual=384*(n//2)+192*(n%2), setup_visual=0,
                          visual=576*n) for k,probs in p.items()}
            for k,a in fees.items():
                assert a['selector_visual']+a['reader_visual'] == a['visual']
            row['outcomes'][c] = (levels,bands,fees)
        yield row


def avg(rows, weights):
    assert rows and all(set(r) == set(rows[0]) for r in rows)
    return stats.average(rows, weights)


def describe(rows):
    fields = [r['assignment'] for r in rows]
    mass = [r['meta']['mass'] for r in rows]
    paired = [w*(1-r['meta']['n']%2/r['meta']['n']) for r,w in zip(rows,mass,strict=True)]
    diag = avg(fields, mass)
    diss = {k:v for k,v in avg(fields,paired).items() if k.endswith('.disagree')}
    # Rate per paired request, conditioned by reweighting the request mass first.
    return dict(cases=len(rows), varied=sum(f['varied'] for f in fields), weighted=diag,
                among_paired=diss, rows=[dict(**r['meta'],**r['assignment']) for r in rows])


def prices(rows, cell):
    weighted = {k:Counter() for k in LAWS}
    raw = {k:Counter() for k in LAWS}
    for item in rows:
        meta = item['meta']
        for law, fees in item['outcomes'][cell][2].items():
            raw[law].update({a:len(meta['galleries'])*b for a,b in fees.items()})
            weighted[law].update({a:meta['mass']*b/meta['n'] for a,b in fees.items()})
    denom = fsum(r['meta']['mass'] for r in rows)
    return dict(raw={k:dict(v) for k,v in raw.items()},
                per_input={k:{a:b/denom for a,b in v.items()} for k,v in weighted.items()})


def aggregate(name, rows, weights, counts, cells, seed):
    names = [c+'.'+term for c in cells for term in CONTRAST]
    assert len(names) == len(set(names)) == (18 if name == 'transfer' else 12)
    num = np.zeros((4,len(weights),len(names),5))
    mass = np.zeros_like(weights)
    detail = {}
    for row in rows:
        g, w = row['meta']['group'],row['meta']['mass']
        mass[g] += w
        for j,c in enumerate(cells):
            num[:,g,2*j:2*j+2] += w*row['outcomes'][c][1]
    near(mass,weights)
    inf = ci.analyze(num[0], weights, counts, names, seed)
    assert inf['planned'] == len(names) and inf['draws'] == 10000
    groups = {'all':rows, 'at_least_four':[r for r in rows if r['meta']['n']>=4]}
    for idx,metric in enumerate(stats.METRICS):
        scores = {}
        for key,part in groups.items():
            assert part
            w = [r['meta']['mass'] for r in part]
            by_cell = scores[key] = {}
            for c in cells:
                by_cell[c] = avg([r['outcomes'][c][0][metric] for r in part],w)
        bands = {k:ci.bounds(t) for k,t in zip(names,num[idx].sum(0)/mass.sum(),strict=True)}
        share = fsum(r['meta']['mass'] for r in groups['at_least_four'])/mass.sum()
        for label,band in bands.items():
            c,gap = label.rsplit('.',1)
            a,b = gap.split('-')
            for key,scale in (('all',1.),('at_least_four',share)):
                z = scores[key][c]
                near(scale*(z[a]-z[b]),band['est'])
            if idx == 0:
                near(inf['scores'][label]['est'],band['est'])
        detail[metric] = dict(levels=scores, signed=bands)
    return dict(name=name, schedules=describe(rows), primary=stats.METRICS[0],
                inference=inf, metrics=detail, prices={c:prices(rows,c) for c in cells})


def join(panel, root):
    """Load only the integrated text schedule before opening the prior result files."""
    frozen = q.prepared(panel, root/'arrival'/q.DEFAULT.name)
    source = data.known.pages.link.read(data.folder(root, data.ROUTES[panel]))
    assert frozen['order'] == source['order']
    galleries,_ = data.read(panel, root)
    weights,design = stats.cohort(panel,galleries)
    return frozen, galleries, weights, design


def rebuild(panel, root=data.DATA):
    if not __debug__:
        raise RuntimeError('enable assertions')
    if panel == 'transfer':
        from .text_transfer import build
        return build(root)
    frozen,galleries,w,design = join(panel,root)
    rows = list(basic(panel,galleries,frozen))
    res = aggregate(panel,rows,w,proxy.draws(panel),CELLS,proxy.SEEDS[panel])
    assert res['schedules']['cases'] == (119 if panel == 'window' else design['eligible_galleries'])
    res.update(design=design, lock={k:v for k,v in frozen.items() if k != 'blocks'})
    return res


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=q.PANELS+('transfer',))
    p.add_argument('--data',type=Path,default=data.DATA)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    with args.out.open('x') as f:
        json.dump(rebuild(args.panel,args.data),f,allow_nan=False,indent=2)
        f.write('\n')
