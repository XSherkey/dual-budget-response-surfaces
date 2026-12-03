'''Load frozen TLE-derived inputs and construct strictly causal failure/stress cases.

v7 causal recovery constraint:
  Every surviving candidate contact e in R(p) must satisfy t_e >= tau (where tau = window[0]
  is the recovery epoch), preventing retroactive rerouting onto pre-outage time slots.
'''
from pathlib import Path
from collections import Counter
import hashlib
import json
import random
import heapq
from solver import Instance, decomposition

HERE = Path(__file__).resolve().parent
INPUTS = HERE / 'inputs'


def save(name, obj):
    p = INPUTS / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def load_nominal(g=14):
    return json.loads((INPUTS / f'nominal_g{g}.json').read_text(encoding='utf-8'))


def valid_route(p, r, c, min_t=None):
    if not r or len(r) != len(set(r)):
        return False
    if c[r[0]]['u'] != p['source'] or c[r[-1]]['v'] != p['destination']:
        return False
    if not (p['release'] <= c[r[0]]['t'] and c[r[-1]]['t'] <= p['deadline']):
        return False
    if min_t is not None and c[r[0]]['t'] < min_t:
        return False
    return all(c[a]['v'] == c[b]['u'] and c[a]['t'] < c[b]['t'] for a, b in zip(r, r[1:]))


def validate_nominal(x):
    contacts = {e['id']: e for e in x['contacts']}
    loads = Counter(e for p in x['packets'] for e in p['old_route'])
    assert all(n <= contacts[e]['capacity'] for e, n in loads.items())
    for p in x['packets']:
        for r in p['routes'] + [p['old_route']]:
            assert valid_route(p, r, contacts), (p['id'], r)


def surviving_paths(packet, contacts, rho, failed, epoch_start, limit=12, max_hops=8):
    '''Up to 12 shortest-hop causal time-respecting paths (t_e >= epoch_start).'''
    eff_release = max(packet['release'], epoch_start)
    arcs = sorted(
        (
            e
            for e in contacts.values()
            if e['id'] not in failed
            and rho[e['id']] > 0
            and eff_release <= e['t'] <= packet['deadline']
        ),
        key=lambda e: (e['t'], e['id']),
    )
    distance = {packet['destination']: 0}
    after = {}
    by_node = {}
    for t in sorted({e['t'] for e in arcs}, reverse=True):
        at = [e for e in arcs if e['t'] == t]
        updates = {}
        for e in at:
            after[e['id']] = distance.get(e['v'], 999)
            updates[e['u']] = min(updates.get(e['u'], 999), 1 + after[e['id']])
        for u, d in updates.items():
            distance[u] = min(distance.get(u, 999), d)
    for e in arcs:
        by_node.setdefault(e['u'], []).append(e)
    if distance.get(packet['source'], 999) > max_hops:
        return []
    heap = [(distance[packet['source']], 0, eff_release - 1, (), packet['source'])]
    out = []
    while heap and len(out) < limit:
        _, h, t, path, node = heapq.heappop(heap)
        if node == packet['destination']:
            if path:
                out.append(path)
            continue
        for e in by_node.get(node, []):
            if e['t'] <= t or h + 1 + after[e['id']] > max_hops:
                continue
            r = path + (e['id'],)
            heapq.heappush(heap, (h + 1 + after[e['id']], h + 1, e['t'], r, e['v']))
    return out


def outage(x, nodes, window=(36, 47), tighten=False, seed=0, label='fault'):
    c = {e['id']: e for e in x['contacts']}
    nodes = set(nodes)
    lo, hi = window
    failed = {e for e, v in c.items() if lo <= v['t'] <= hi and (v['u'] in nodes or v['v'] in nodes)}
    affected = [p for p in x['packets'] if set(p['old_route']) & failed]
    ids = {p['id'] for p in affected}
    warm = Counter(e for p in x['packets'] if p['id'] not in ids for e in p['old_route'] if e not in failed)
    rho = {e: max(0, v['capacity'] - warm[e]) for e, v in c.items() if e not in failed}
    routes = {
        p['id']: tuple(sorted(surviving_paths(p, c, rho, failed, epoch_start=lo)))
        for p in affected
    }
    if tighten:
        demand = Counter(e for p in routes for e in {e for r in routes[p] for e in r})
        rho = {
            e: (min(v, 1 if demand[e] <= 4 else 2) if demand[e] >= 2 else v)
            for e, v in rho.items()
        }
    rng = random.Random(seed)
    weights = {
        p['id']: (rng.randint(1, 5) if tighten else p['weight'])
        for p in sorted(affected, key=lambda p: p['id'])
    }
    inst = Instance(
        label,
        routes,
        weights,
        rho,
        {p['id']: tuple(p['old_route']) for p in affected},
        c,
        dict(
            nodes=sorted(nodes),
            window=list(window),
            recovery_epoch=lo,
            failed_contacts=sorted(failed),
            n_affected=len(affected),
            n_repairable=sum(bool(rs) for rs in routes.values()),
            B_hat=sum(min(map(len, rs)) for rs in routes.values() if rs),
            capacity_regime='congested residual 1/2' if tighten else 'nominal residual',
            seed=seed,
        ),
    )
    for p in affected:
        for r in routes[p['id']]:
            assert valid_route(p, r, c, min_t=lo) and not (set(r) & failed)
    return inst


def stress(size=12, seed=0, clusters=3, bridge=False):
    '''Temporal chain with endpoint-consistent shared/private alternative routes.'''
    assert size % 3 == 0
    c = {}
    routes = {}
    weights = {}
    old = {}
    rho = {}
    rng = random.Random(seed)

    def contact(e, u, v, t, cap=1):
        c[e] = dict(id=e, u=u, v=v, t=t, capacity=cap)
        rho[e] = cap
        return e

    for ci in range(clusters):
        blocks = size // 3
        shared = [contact(f'c{ci}_{j}', f'N{ci}_{j}', f'N{ci}_{j+1}', 20 * j + 10) for j in range(blocks + 1)]
        for j in range(blocks):
            root = f'{ci}_{j:02d}'
            e, n = shared[j : j + 2]
            long = (
                n,
                contact(root + 'l1', c[n]['v'], root + 'L1', 20 * j + 31, 2),
                contact(root + 'l2', root + 'L1', root + 'L2', 20 * j + 32, 2),
                contact(root + 'l3', root + 'L2', root + 'D', 20 * j + 33, 2),
            )
            private = (
                contact(root + 'a1', c[e]['u'], root + 'X', 20 * j + 11, 2),
                contact(root + 'a2', root + 'X', c[e]['v'], 20 * j + 12, 2),
            )
            medium = (e, n)
            for kind, base, opts in [(1, 7, (long,)), (2, 5, ((e,), private)), (3, 6, (medium,))]:
                p = f'p{ci}_{j:02d}_{kind}'
                routes[p] = tuple(sorted(opts))
                weights[p] = base if seed == 0 else max(1, base + rng.choice([-1, 0, 1]))
                old[p] = (f'failed_{p}',)
    if bridge:
        common = contact('nonbinding_bridge', 'COLLECT', 'SINK', 10000, len(routes))
        for index, (p, opts) in enumerate(routes.items()):
            terminal = c[opts[0][-1]]['v']
            link = contact('terminal_' + p, terminal, 'COLLECT', 9000 + index, 1)
            routes[p] = tuple(r + (link, common) for r in opts)
    for p, opts in routes.items():
        for r in opts:
            assert all(c[a]['v'] == c[b]['u'] and c[a]['t'] < c[b]['t'] for a, b in zip(r, r[1:]))
        assert len({(c[r[0]]['u'], c[r[-1]]['v']) for r in opts}) == 1
    return Instance(
        f'stress_{size}_s{seed}' + ('_bridge' if bridge else ''),
        routes,
        weights,
        rho,
        old,
        c,
        dict(
            component_size=size,
            seed=seed,
            recovery_epoch=10,
            n_affected=len(routes),
            n_repairable=len(routes),
            B_hat=sum(min(map(len, rs)) for rs in routes.values()),
            bridge=bridge,
        ),
    )


def dump_instance(inst):
    return dict(
        label=inst.label,
        routes=inst.routes,
        weights=inst.weights,
        rho=inst.rho,
        old=inst.old,
        contacts=inst.contacts,
        meta=inst.meta,
        costs=inst.costs,
    )
