"""Anonymous question-by-supplier answer tables, masks and controls for the order tests."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import gzip,json
from . import order_scores as out, arrival_inputs as source, arrival_stats, arrival_policy as menus
from . import location_inputs as loc, session_inputs as cache, bank_inputs as bank
from . import document_reuse as doc, document_answers as qa, census
from .order_scores import Call,Execution,Case,HALF,mean,charge

DATA = source.DATA
BASIC = ('double','triple','window')
EXTRA = ('locations','sessions','bank-two','bank-window')
LARGE = ('physical-mp','physical-external','answers-mp','answers-external')
PARTS = BASIC+EXTRA+LARGE


def emission(key,page,calls):
    for row in calls:source.known.graded(row)
    _,_,length,cap,first,any_step,_,_ = calls[0]
    assert all(t[2:]==calls[0][2:] for t in calls)
    return Call(key,mean(F(t[0]) for t in calls),page,length,bool(cap or first),bool(cap or any_step))


def fixed(calls):
    return [[(F(1),x)] for x in calls]


def shared(rows,picks):
    return [[a[t] for a in rows] for t in picks]


def basic(g,cell,m):
    sel = g['questions']
    reader,menu = cell.split('.')
    rows = [t['readers'][reader] for t in sel]
    def one(r,k,slot=-1):
        return emission(k,slot,r['calls'][k])
    columns = [[one(r,menu+str(j),j) for j in range(m)] for r in rows]
    choices = [q['large'] for q in sel]
    control = dict(Short=fixed(v[t['small']] for v,t in zip(columns,sel,strict=True)),
                   B576=fixed(one(r,'b576') for r in rows),
                   Widen=[[(HALF,one(r,k)) for k in ('b384','b768')] for r in rows])
    q = mean(t['selector_text'] for t in sel)
    b = 2*mean(t['reader_text'] for t in rows)
    fees = dict(Shared=charge(384,768,0,q,b,0,0,m),Short=charge(384,768,0,2*q,b,0,0,2*m),
                B576=charge(0,1152,0,0,b,0,0,0),Widen=charge(0,1152,0,0,b,0,0,0))
    if m==2:
        own = [row[t].grade for row,t in zip(columns,choices,strict=True)]
        other = [row[1-t].grade for row,t in zip(columns,choices,strict=True)]
        out.theory.binary(choices,own,other)
    return Execution(len(sel),shared(columns,choices),control,fees,columns)


def location(g,detail,tag):
    row = detail['records']
    masks = detail['masks']
    sel = g['questions']
    large = [t['large'] for t in sel]
    small = [t['small'] for t in sel]
    def action(j,donor,kind):
        name = loc.policy.assign(kind,j,donor,donor,large,small)
        k = name.split('.')[-1]
        return emission(masks[name],-1 if k=='b384' else int(k[-1]),[row[j]['calls'][name]])
    q = mean(t['selector_text'] for t in sel)
    b = 2*mean(t['reader_text'] for t in row)
    if tag=='E':
        controls = {key:fixed(action(i,i,key) for i in range(4)) for key in ('Own','B')}
        fees = dict(Shared=charge(0,768,1,0,b,0,0,0),Own=charge(0,768,2,0,b,0,0,0),
                    B=charge(0,768,0,0,b,0,0,0))
    else:
        controls = dict(ShortRI=fixed(action(i,i,'Short') for i in range(4)))
        fees = dict(Shared=charge(384,768,2 if tag=='10' else 1,q,b,0,0,2),
                    ShortRI=charge(384,768,2,2*q,b,0,0,4))
    return Execution(4,[[action(j,i,tag) for j in range(4)] for i in range(4)],controls,fees,None)


def session(g,rows,tag):
    sel = g['questions']
    def action(r,k,j=-1):
        return emission(k,j,[r['calls'][k]])
    columns = [[action(r,tag+str(j),j) for j in range(2)] for r in rows]
    split = [source.chosen(r['scores'],2) for r in rows]
    b = 2*mean(t['reader_text'] for t in rows)
    q = mean(t['selector_text'] for t in sel)
    controls = dict(Wide=fixed(action(r,'b768') for r in rows),
                    NewShort=fixed(action(r,'s'+tag+str(j),j) for r,j in zip(rows,split,strict=True)))
    fees = dict(Shared=charge(384,384,0,q,b-18,0,18,2),Wide=charge(0,768,0,0,b-18,0,18,0),
                NewShort=charge(192,576,0,2*q-78,b,78,0,4))
    return Execution(4,shared(columns,[q['large'] for q in sel]),controls,fees,None)


def isolated(g,rows,prior):
    sel = g['questions']
    cols = [[emission(k,j,r['calls'][k]) for j,k in enumerate(('first','second'))] for r in rows]
    chosen = [source.chosen(r['scores'],2) for r in rows]
    if prior is None:
        wide = [emission('wide',-1,r['calls']['wide']) for r in rows]
    else:
        wide = [emission('wide',-1,[r['calls']['b768']]) for r in prior]
    controls = dict(A=fixed(row[j] for row,j in zip(cols,chosen,strict=True)),W=fixed(wide))
    b = 2*mean(t['text'] for t in rows)-36
    q = mean(t['selector_text'] for t in sel)-32
    fees = dict(Shared=charge(0,768,0,q,b+32,0,32,2),A=charge(0,768,0,2*q,b+32,0,32,4),
                W=charge(0,768,0,0,b+18,0,18,0))
    out.theory.binary(chosen,[row[j].grade for row,j in zip(cols,chosen,strict=True)],
                      [row[1-j].grade for row,j in zip(cols,chosen,strict=True)])
    return Execution(len(sel),shared(cols,chosen),controls,fees,cols)


def blocks(name,root=DATA):
    if name in LARGE:
        return documents(name,root)
    panel = name if name in BASIC else ('double' if name=='bank-two' else 'window')
    if name in BASIC:
        views,_ = source.read(panel,root)
        cells = menus.CELLS
        def get(g,c):return basic(g,c,menus.PAGES[panel])
    elif name=='locations':
        views,v,_ = loc.read(root)
        cells = [m+'.'+f for m in loc.MODELS for f in ('E','10','11')]
        def get(g,c):return location(g,v[c[0]][g['gallery']],c.split('.')[1])
    elif name=='sessions':
        views,_,v,_ = cache.read(root)
        cells = ['joint.ratio','joint.one']
        def get(g,c):return session(g,v[g['gallery']],c.split('.')[1])
    elif name in ('bank-window','bank-two'):
        obj,u,prior,_ = bank.read(root)
        views,v = u[panel],obj['rows'][panel]
        cells = ['bank']
        def get(g,c):
            j = g['gallery']
            return isolated(g,v[j],prior[j] if panel=='window' else None)
    else:
        raise ValueError('panel')
    mass,meta = arrival_stats.cohort(panel,views)
    sizes = Counter()
    for g in views:sizes[g['group']] += len(g['questions'])
    d = 2 if panel=='window' else 1
    casebook = {c:[] for c in cells}
    for start in range(0,len(views),d):
        displays = views[start:start+d]
        n = len(displays[0]['questions'])
        cluster = displays[0]['group']
        assert all(v['group']==cluster and v['gallery']==start+i and len(v['questions'])==n
                   for i,v in enumerate(displays))
        if n<2:continue
        w = F(n*d,sizes[cluster])
        for c in cells:
            casebook[c].append(Case(cluster,[v['gallery'] for v in displays],w,[get(g,c) for g in displays]))
    for seq in casebook.values():
        assert len(seq)*d==meta['eligible_galleries']
        assert sum(g.n*d for g in seq)==meta['eligible_inputs']
        assert abs(float(sum(g.mass for g in seq))-mass.sum())<1e-10
    return casebook


def documents(name,root):
    """Full physical page credit and, only with full supplier coverage, answer credit."""
    kind,k = name.split('-')
    k = 'long' if k=='mp' else 'external'
    pure = kind=='physical'
    root = root/'transfer'
    complete = not pure and (root/census.FILE).is_file()
    if pure:
        obj = doc.read(root)
    elif complete:
        # The all-page measurement includes exact prompt lengths and every supplier decision.
        obj,table = census.read(root)
        doc.validate(obj)
        assert set(table)=={'physical','mode',*census.PANELS}
        if table['mode']!='census' or table['physical']!=census.design.digest(obj):
            raise ValueError('page census and documents disagree')
        census.panel(obj,table,k)
        lengths = table[k]
    else:
        obj,table,draw = qa.read(root)
        if table['mode']!='full':
            raise ValueError('cannot optimize a sampled supplier table')
        qa.panel(obj,table,draw,k)
        lengths = json.loads((root/'order-lengths.json').read_bytes())[k]
        assert len(lengths)==len(obj[k])
    seq = []
    for j,e in enumerate(obj[k]):
        n,m = len(e['targets']),len(e['pixel'])
        picks = [doc.choice(row) for row in e['scores']]
        if pure:
            cols = [[Call('page'+str(slot),value,slot,0,False,False) for slot,value in enumerate(row)]
                    for row in doc.payable(e,int(k=='external'))]
            b = read = 0
        else:
            t = table[k][j]
            cols = [{p:emission('page'+str(p),p,call) for p,call in zip(slots,calls,strict=True)}
                    for slots,calls in zip(t['cells'],t['answers'],strict=True)]
            assert all({0,*picks}<=row.keys() for row in cols)
            v = lengths[j]
            assert v['file']==t['file']==e['file'] and len(v['text'])==n
            assert all(type(i) is int and i>21 for i in v['text'])
            b = 2*mean(v['text'])
            read = 768
        controls = {'F':fixed(r[0] for r in cols)}
        q = m*(39+mean(e['length']))
        fees = dict(Shared=charge(192*m,read,0,q,b,0,0,m),F=charge(0,read,0,0,b,0,0,0))
        if not pure:
            controls['C'] = fixed(r[p] for r,p in zip(cols,picks,strict=True))
            fees['C'] = charge(384*m,read,0,2*q,b,0,0,2*m)
        group = e['unit'] if k=='long' else e['content']
        seq.append(Case(group,[e['file']],n*doc.weight(obj,k,e,False),[
            Execution(n,shared(cols,picks),controls,fees,cols if pure else None)]))
    return {kind:seq}


def run(name,root=DATA):
    rows = blocks(name,root)
    summary = {}
    certificates = {}
    pure = name.startswith('physical-')
    for c,cases in rows.items():
        summary[c],certificates[c] = out.run(cases,basic=name in BASIC)
        if pure:
            # This endpoint has no generation at all. Never report artificial bounds or lengths.
            for part in summary[c].values():
                if part is None:continue
                for k in list(part['levels']):
                    if k.startswith('generated.'):del part['levels'][k]
                for v in part['shifts'].values():
                    for flag in out.BOUNDS:del v[flag]
                for ctrls in part['crossings'].values():
                    for t in ctrls.values():
                        del t['first'],t['any_tie']
                        for a in ('high_minus_control','control_minus_low'):
                            for flag in out.BOUNDS:t[a].pop(flag,None)
    return dict(panel=name,cells=summary),dict(panel=name,cells=certificates)


def packed(obj):
    return gzip.compress(json.dumps(obj,default=out.theory.serial,allow_nan=False,
                                    separators=(',',':'),sort_keys=True).encode(),mtime=0)


def main():
    if not __debug__:raise RuntimeError('keep checks enabled')
    p = ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=PARTS)
    p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--out',type=Path)
    p.add_argument('--certificates',type=Path,help='exact prices and workloads, gzip JSON')
    args = p.parse_args()
    summary,certificates = run(args.panel,args.data)
    if args.certificates:
        with args.certificates.open('xb') as f:f.write(packed(certificates))
    result = json.dumps(summary,allow_nan=False,indent=2)
    if args.out:
        with args.out.open('x') as f:f.write(result+'\n')
    else:print(result)


if __name__=='__main__':
    main()
