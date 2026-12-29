"""Frozen workload, environment-neutral plan and atomic shard helpers."""
from pathlib import Path
from time import perf_counter_ns as now
from types import SimpleNamespace
import hashlib
import json
import math
import os
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
DATA = ROOT/'cloud_inputs'
PAI = ['PAI-'+x for x in ('5min','1min','event1','event2','event5','large')]
BASE = ['Corr40','Corr120','Hetero120','Ultra80']
ALL = ([f'{s}_d{d}' for s in BASE for d in (1,2,4,8,16)] +
       [f'{s}160_d{d}' for s in ('Corr','Hetero') for d in (1,4,16)] + PAI)
ABL = ['Corr40_d1','Corr120_d1','Ultra80_d1','PAI-1min','PAI-event5','PAI-large']
MEM = ['Corr40_d1','Corr120_d1','Corr160_d1','Hetero120_d1','Ultra80_d1','PAI-1min','PAI-large']
SCALE = ['Corr120_d1','Hetero120_d1','Ultra80_d1','Corr120_d16']
LAT = ['Corr120_d1','Corr160_d1','Ultra80_d1','PAI-1min','PAI-large']
SUPP = ['Ultra80_d1','Corr120_d1','PAI-1min']
STATIC = [s+'_d1' for s in BASE]+[PAI[0]]
VW,CO,NS,WB = 'NB-VW','NB-Coupled','NB-VW-NoStop','WB-VW'
DUAL,PQ,MPQ,EX = 'Memoized Warm Dual','Per-Query FPTAS','Memoized Per-Query FPTAS','Exact-DP'
CORE = ['FS','FB',CO,VW]
ORDERS = ['row-serpentine','random','zipf','repeat']
from phase2_orders import queries


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):
            h.update(part)
    return h.hexdigest()


def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(path.suffix+'.partial')
    tmp.write_bytes(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode())
    tmp.replace(path)


def verify_bundle():
    manifest = ROOT/'bundle_manifest.json'
    for name,h in read(manifest)['files'].items():
        if sha(ROOT/name)!=h:
            raise ValueError(f'changed bundle file {name}')
    return sha(manifest)


def dest(smoke):
    return ROOT/'.cloud_prep'/'smoke' if smoke else ROOT/'results_cloud'


def matrix(smoke=False):
    def entries(suite,streams,modes,p=32):
        for stream in streams if not smoke else [PAI[0]]:
            yield suite,stream,2 if smoke else p,modes(stream)
    groups = list(entries('A',ALL,lambda s:CORE+([NS] if smoke or s in ABL else [])))
    groups += list(entries('B',PAI,lambda s:['FS',CO,VW,DUAL]))
    for p in ((2,) if smoke else (1,4,16,32)):
        groups += list(entries('C',SCALE,lambda s:['FB',VW],p))
    groups += list(entries('D',LAT,lambda s:[CO,VW]+([WB] if smoke or s in SUPP else [])))
    groups += list(entries('E',STATIC,lambda s:['FB',PQ,EX,MPQ]))
    groups += list(entries('A-Mem',MEM,lambda s:CORE+([NS] if smoke or s in ABL else [])))
    groups += list(entries('E-Mem',STATIC,lambda s:['FB',PQ,EX,MPQ]))
    for r in range(1 if smoke else 5):
        for i,(suite,series,p,modes) in enumerate(groups):
            rot = (r+i)%len(modes)
            for mode in modes[rot:]+modes[:rot]:
                key = f'{suite}_{series}_{mode.replace(" ","-")}_p{p}_r{r}'
                yield dict(suite=suite,series=series,p=p,mode=mode,rep=r,key=key,smoke=smoke)


def pai(f,pool):
    from generate_160_streams import instance
    data = dict(label='pai',weights={},routes={},old={},contacts={},costs={},rho={},meta={})
    groups = []
    for i,group in enumerate(f['groups']):
        groups.append([f'task{n}' for n in group])
        for n in group:
            a,z,g = pool[str(n)]
            name = f'task{n}'
            price = max(1,math.ceil((g/100)*(z-a)/3600))
            data['weights'][name] = 1+math.ceil(g/100)
            data['routes'][name] = []
            data['old'][name] = []
            for tier in (0,1):
                edge = f'c{i}:{min(4,math.ceil(g/100)-1)}:{tier}'
                tail = f'{name}:{tier}'
                data['costs'].update({edge:0,tail:price+tier})
                data['rho'].update({edge:2,tail:1})
                data['routes'][name].append([edge,tail])
    return instance(data),groups


def snapshots(series,smoke):
    import local_reference as local
    from generate_160_streams import instance,source
    ds = read(DATA/(series+'.json'))
    frames = ds['frames'][:2] if smoke else ds['frames']
    if series in PAI:
        pool = read(DATA/'window.json')['pool']
        for f in frames:
            inst,groups = pai(f,pool)
            yield ds,inst,groups,f
    else:
        _,raw,meta = source(ds['name'])
        assert meta['sha']==ds['sha']
        inst = instance(read(raw))
        groups = local.decomposition(inst)
        assert len(groups)==ds['M']
        for f in frames:
            for task,(old,new) in f.get('delta',{}).items():
                assert inst.weights[task]==old
                inst.weights[task] = new
            yield ds,inst,groups,f


def rebuild(inst,groups,ds,ids,p):
    import local_reference as local
    if not ids:
        return {}
    core = SimpleNamespace(exact_frontier=local.exact_frontier,
                           decomposition=lambda _:[groups[i] for i in ids])
    return dict(zip(ids,local.exact_fronts(core,inst,ds['K'],ds['B'],min(p,len(ids)))))


def check_fronts(f,fronts):
    for i,rows in f['fronts'].items():
        assert [list(z[:3]) for z in fronts[int(i)]]==rows, i


def sweep(k,b,smoke=False):
    import numpy as np
    orders = queries(k,b,1001)
    seq = orders['monotone']
    orders['row-serpentine'] = [pt for i in range(32) for pt in seq[32*i:32*i+32][::(-1 if i%2 else 1)]]
    orders['random'] = seq.copy()
    random.Random(4201).shuffle(orders['random'])
    # Greedy farthest remaining request, Euclidean distance in normalized budgets.
    pts = np.array(seq,dtype=float)/[max(1,k),max(1,b)]
    active = np.ones(len(seq),bool)
    ix = 0
    jump = []
    for j in range(len(seq)):
        jump.append(seq[ix])
        active[ix] = False
        dist = np.sum((pts-pts[ix])**2,axis=1)
        dist[~active] = -1
        ix = int(dist.argmax())
    orders['jump'] = jump
    return {key:vals[:8] if smoke else vals for key,vals in orders.items()}


def audit(inst,key,ans,tree=None):
    import local_reference as local
    v,w = ans[:2]
    assert isinstance(w,dict) and all(w.values())
    z = local.checked(inst,w,*key)
    assert z['value']==v and z['K']==len(w)
    if tree is not None:
        root = tree.nodes[-1]
        pos = tree._query_index(root,*key)
        assert tuple(root.table[pos])==(z['K'],z['B'],v) and ans[2]==tree.witness_epoch
    return v


def gap(v,opt):
    assert 0<=v<=opt
    return 100*(opt-v)/opt if opt else 0.


def crossover(a,b):
    """First 1-based query strictly faster from there through the last query."""
    assert len(a)==len(b) and len(a)
    last = max((i for i,(x,y) in enumerate(zip(a,b),1) if x>=y),default=0)
    return last+1 if last<len(a) else None


def cumulative(chunks):
    total = 0
    out = []
    for setup,ns in chunks:
        total += setup
        for dt in ns:
            total += dt
            out.append(total)
    return out
