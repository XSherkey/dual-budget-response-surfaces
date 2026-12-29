"""Freeze the six new streams using the existing synthetic perturbation protocol."""
import hashlib
import json
import sys
from pathlib import Path
from random import Random
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'cloud_inputs'
sys.path.insert(0, str(ROOT / 'src'))
import local_reference as local

CASES = {'Corr40':'corr40','Corr120':'corr','Hetero120':'hetero','Ultra80':'ultra',
         'Corr160':'corr160','Hetero160':'hetero160'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(name):
    big = name.endswith('160')
    proto = 'protocol_revision.json' if big else 'protocol.json'
    protocol = DATA / proto
    meta = json.loads(protocol.read_bytes())['datasets'][CASES[name]]
    raw = DATA / ('input_' + name.lower() + '.json')
    if sha(raw) != meta['sha']:
        raise ValueError(f'input digest mismatch {raw}')
    return protocol, raw, meta


def instance(d):
    return local.Instance(**dict(d, routes={k:list(map(tuple,v)) for k,v in d['routes'].items()}))


def generate(name, ix):
    _, path, meta = source(name)
    K, B = meta['env']
    inst = instance(json.loads(path.read_bytes()))
    groups = local.decomposition(inst)
    assert len(groups) == 160
    def grid(ids):
        core = SimpleNamespace(decomposition=lambda _:[groups[i] for i in ids],
                               exact_frontier=local.exact_frontier)
        return {i:[row[:3] for row in f] for i,f in
                zip(ids, local.exact_fronts(core,inst,K,B,1))}
    initial = grid(range(160))
    for d in (1,4,16):
        seed = 20261227 + 100*ix + d
        rng = Random(seed)
        inst = instance(json.loads(path.read_bytes()))
        frames = [dict(fronts=initial)]
        for _ in range(10):
            ids = sorted(rng.sample(range(160),d))
            delta = {}
            for i in ids:
                jobs = groups[i]
                picked = rng.sample(jobs,2)
                size = lambda tasks:sum(len(inst.routes[p]) for p in tasks)
                assert .1 <= size(picked)/size(jobs) <= .2
                for p in picked:
                    v = inst.weights[p]
                    inc = max(1,round(.15*v))*rng.choice([-1,1])
                    inst.weights[p] = max(1,v+inc) if v>1 else 2
                    delta[p] = [v,inst.weights[p]]
            frames.append(dict(fronts=grid(ids),delta=delta))
        payload = dict(name=name,d=d,M=160,K=K,B=B,seed=seed,sha=meta['sha'],frames=frames)
        dest = DATA / f'{name}_d{d}.json'
        blob = json.dumps(payload, separators=(',',':'), allow_nan=False).encode()
        if dest.exists():
            if dest.read_bytes() != blob:
                raise ValueError(f'frozen data differs {dest}')
        else:
            tmp = dest.with_suffix('.partial')
            tmp.write_bytes(blob)
            tmp.replace(dest)
        print(dest.name, sha(dest), flush=True)


if __name__ == '__main__':
    DATA.mkdir(exist_ok=True)
    for i,n in enumerate(('Corr160','Hetero160'),4):
        generate(n,i)
