'''Deterministic unit-demand DRRP solvers and independently checked assignments.

v7 improvements:
1. True active boundary signature E_partial(j) = E_bot(C_i) \cap Past(j) \cap Future(j),
   eliminating zero-padded coordinates outside Past(j) and making beta_i(pi) order-sensitive.
2. Deterministic temporal-boundary reservation ordering (earliest/latest bottleneck contact time)
   to minimize ordered active-boundary width beta_i(pi), alongside ID-order ablation support.
3. Full-load vs. active-boundary vs. load-agnostic signature modes for exact state-compression ablation.
'''
from collections import Counter, defaultdict
from dataclasses import dataclass
import warnings
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix


@dataclass
class Instance:
    label: str
    routes: dict
    weights: dict
    rho: dict
    old: dict
    contacts: dict
    meta: dict
    costs: dict = None

    @property
    def pids(self):
        return sorted(self.weights)

    def cost(self, p, r):
        base = sum(self.costs.get(e, 1) for e in r) if self.costs else len(r)
        return base + self.meta.get('deletion_per_old_hop', 0) * len(self.old[p])


def stats(inst, assignment):
    load = Counter(e for r in assignment.values() if r for e in r)
    assert all(load[e] <= inst.rho[e] for e in load), 'capacity violation'
    for p, r in assignment.items():
        assert p in inst.weights
        assert r is None or tuple(r) in inst.routes[p], (p, r)
    selected = [p for p, r in assignment.items() if r]
    return dict(
        value=sum(inst.weights[p] for p in selected),
        K=len(selected),
        B=sum(inst.cost(p, assignment[p]) for p in selected),
        assignment={p: list(assignment[p]) for p in selected},
    )


def checked(inst, assignment, K, B):
    out = stats(inst, assignment)
    assert out['K'] <= K and out['B'] <= B, 'budget violation'
    return out


def decomposition(inst, capacitated=True):
    '''Construct conflict graph on pre-filtered surviving positive-residual routes.'''
    owners = defaultdict(set)
    for p in inst.pids:
        for e in {e for r in inst.routes[p] for e in r}:
            assert inst.rho[e] > 0, f'zero-residual contact {e} must be filtered before graph build'
            owners[e].add(p)
    adj = {p: set() for p in inst.pids}
    for e, users in owners.items():
        if len(users) < 2 or (capacitated and len(users) <= inst.rho[e]):
            continue
        for p in users:
            adj[p].update(users - {p})
    comps = []
    seen = set()
    for p in inst.pids:
        if p in seen:
            continue
        stack = [p]
        seen.add(p)
        group = []
        while stack:
            q = stack.pop()
            group.append(q)
            for v in sorted(adj[q], reverse=True):
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(sorted(group))
    return sorted(comps, key=lambda c: (-len(c), c[0]))


def component_order(inst, comp, bottlenecks, order_mode='temporal'):
    '''Deterministic reservation ordering within a component.'''
    if order_mode == 'id' or not bottlenecks:
        return sorted(comp)

    def key_fn(p):
        times = [
            inst.contacts[e]['t']
            for r in inst.routes[p]
            for e in r
            if e in bottlenecks and e in inst.contacts
        ]
        if not times:
            times = [inst.contacts[e]['t'] for r in inst.routes[p] for e in r if e in inst.contacts]
        if not times:
            return (10**9, 10**9, p)
        return (min(times), max(times), p)

    return sorted(comp, key=key_fn)


def pareto(states):
    states = sorted(states, key=lambda s: (s[0], s[1], -s[2], s[3], s[4]))
    out = []
    for s in states:
        if not any(t[0] <= s[0] and t[1] <= s[1] and t[2] >= s[2] for t in out):
            out.append(s)
    return out


def frontier(inst, comp, K, B, safe=True, width=None, sig_mode=None, order_mode='temporal'):
    '''Construct component Pareto frontier.

    sig_mode:
      - 'active': active boundary bottlenecks E_partial(j) = E_bot \cap Past(j) \cap Future(j)
      - 'full':   all component bottlenecks E_bot(C_i) retained at every step
      - 'none':   load-agnostic pruning (ignores load signature in dominance)
    '''
    if sig_mode is None:
        sig_mode = 'active' if safe else 'none'

    owner = Counter(e for p in comp for e in {e for r in inst.routes[p] for e in r})
    bottlenecks = {e for e, n in owner.items() if n > inst.rho[e]}
    order = component_order(inst, comp, bottlenecks, order_mode=order_mode)
    n_comp = len(order)

    # Precompute Past(j) and Future(j) for j = 0, ..., n_comp
    past_sets = [set()]
    acc_past = set()
    for p in order:
        acc_past = acc_past | {e for r in inst.routes[p] for e in r}
        past_sets.append(acc_past)

    future_sets = [None] * (n_comp + 1)
    future_sets[n_comp] = set()
    acc_fut = set()
    for idx in range(n_comp - 1, -1, -1):
        acc_fut = acc_fut | {e for r in inst.routes[order[idx]] for e in r}
        future_sets[idx] = acc_fut

    all_bot_tuple = tuple(sorted(bottlenecks))
    boundary_tuples = []
    for j in range(n_comp + 1):
        if sig_mode == 'full':
            boundary_tuples.append(all_bot_tuple if j < n_comp else ())
        elif sig_mode == 'none':
            boundary_tuples.append(all_bot_tuple if j < n_comp else ())
        else:
            boundary_tuples.append(tuple(sorted(bottlenecks & past_sets[j] & future_sets[j])))

    previous = boundary_tuples[0]
    states = [(0, 0, 0, (0,) * len(previous), ())]
    trace = []
    peak = 1
    total_generated = 0

    for j, p in enumerate(order, start=1):
        active = boundary_tuples[j]
        loc = {e: i for i, e in enumerate(previous)}
        generated = {}
        route_options = sorted(inst.routes[p], key=lambda r: (inst.cost(p, r), r))
        for k, b, v, sig, choices in states:
            for index, r in [(-1, None)] + list(enumerate(route_options)):
                kn = k + int(r is not None)
                bn = b + (inst.cost(p, r) if r else 0)
                if kn > K or bn > B:
                    continue
                if r and any(sig[loc[e]] + 1 > inst.rho[e] for e in r if e in loc):
                    continue
                sn = tuple(
                    (sig[loc[e]] if e in loc else 0) + int(r is not None and e in r)
                    for e in active
                )
                vn = v + (inst.weights[p] if r else 0)
                candidate = (kn, bn, vn, sn, choices + (index,))
                key = (kn, bn, sn) if sig_mode != 'none' else (kn, bn)
                old = generated.get(key)
                if old is None or (-vn, sn, candidate[4]) < (-old[2], old[3], old[4]):
                    generated[key] = candidate
        total_generated += len(generated)
        groups = defaultdict(list)
        for s in generated.values():
            groups[s[3] if sig_mode != 'none' else ()].append(s)
        nxt = [s for sig in sorted(groups) for s in pareto(groups[sig])]
        peak = max(peak, len(nxt))
        if width is not None and len(nxt) > width:
            rank = lambda s: (-s[2], sum(s[3]), s[0], s[1], s[3], s[4])
            ranked = sorted(nxt, key=rank)
            zero = next(s for s in ranked if s[0] == 0)
            keep = [zero]
            if ranked[0] != zero:
                keep.append(ranked[0])
            seen = {(s[0], s[1]) for s in keep}
            first = []
            rest = []
            for s in ranked:
                if s in keep:
                    continue
                kb = (s[0], s[1])
                if kb not in seen:
                    first.append(s)
                    seen.add(kb)
                else:
                    rest.append(s)
            nxt = (keep + first + rest)[:width]
        states = nxt
        previous = active
        best = max(s[2] for s in states)
        assert not trace or best >= trace[-1], 'DROP completion lost incumbent'
        trace.append(best)

    result = []
    for k, b, v, sig, choices in pareto(states):
        assignment = {}
        for p, index in zip(order, choices):
            opts = sorted(inst.routes[p], key=lambda r: (inst.cost(p, r), r))
            assignment[p] = opts[index] if index >= 0 else None
        out = checked(inst, assignment, K, B)
        assert (k, b, v) == (out['K'], out['B'], out['value'])
        result.append((k, b, v, assignment))
    assert any(k == b == v == 0 for k, b, v, _ in result)

    true_beta = max([len(bottlenecks & past_sets[j] & future_sets[j]) for j in range(n_comp + 1)] + [0])
    diag = dict(
        order=order,
        order_mode=order_mode,
        sig_mode=sig_mode,
        n_bottlenecks=len(bottlenecks),
        ordered_active_boundary_width=true_beta,
        peak_states=peak,
        total_generated_states=total_generated,
        frontier_size=len(result),
        incumbent_trace=trace,
    )
    return result, diag


def combine(inst, frontiers, K, B):
    dp = {(0, 0): (0, {})}
    for f in frontiers:
        new = {}
        for (k, b), (v, a) in sorted(dp.items()):
            for ki, bi, vi, ai in f:
                if k + ki > K or b + bi > B:
                    continue
                key = (k + ki, b + bi)
                val = v + vi
                if key not in new or val > new[key][0]:
                    new[key] = (val, a | ai)
        assert new, 'zero-budget component option missing'
        dp = new
    key = min(dp, key=lambda x: (-dp[x][0], x[0], x[1]))
    return checked(inst, dp[key][1], K, B)


def decomp(inst, K, B, safe=True, width=80, theta=10, capacitated=True, sig_mode=None, order_mode='temporal'):
    comps = decomposition(inst, capacitated)
    fs = []
    diagnostics = []
    for c in comps:
        f, d = frontier(
            inst,
            c,
            K,
            B,
            safe=safe,
            width=None if len(c) <= theta else width,
            sig_mode=sig_mode,
            order_mode=order_mode,
        )
        fs.append(f)
        diagnostics.append(d)
    out = combine(inst, fs, K, B)
    out.update(
        comp_sizes=list(map(len, comps)),
        max_beta=max([d['ordered_active_boundary_width'] for d in diagnostics] + [0]),
        n_bottlenecks=max([d['n_bottlenecks'] for d in diagnostics] + [0]),
        peak_states=max([d['peak_states'] for d in diagnostics] + [0]),
        total_generated_states=sum(d['total_generated_states'] for d in diagnostics),
        diagnostics=diagnostics,
    )
    return out


def milp_blocks(inst, K, B, groups=None, route_pids=None):
    '''Exact block master: route blocks plus optional exact small-component columns.'''
    if route_pids is None:
        route_pids = inst.pids
    groups = groups or []
    variables = []
    values = []
    ks = []
    bs = []
    assignments = []
    bounds_lo = []
    bounds_hi = []
    rr = []
    cc = []
    vv = []

    def row(coeff, lo, hi):
        row_id = len(bounds_lo)
        bounds_lo.append(lo)
        bounds_hi.append(hi)
        for col, val in coeff:
            rr.append(row_id)
            cc.append(col)
            vv.append(val)

    users = defaultdict(list)
    for p in sorted(route_pids):
        indices = []
        for r in sorted(inst.routes[p]):
            j = len(values)
            indices.append(j)
            variables.append((p, r))
            values.append(inst.weights[p])
            ks.append(1)
            bs.append(inst.cost(p, r))
            assignments.append({p: r})
            for e in r:
                users[e].append(j)
        if indices:
            row([(j, 1) for j in indices], -np.inf, 1)
    for e in sorted(users):
        row([(j, 1) for j in users[e]], -np.inf, inst.rho[e])
    for options in groups:
        indices = []
        for k, b, v, a in options:
            j = len(values)
            indices.append(j)
            variables.append(None)
            values.append(v)
            ks.append(k)
            bs.append(b)
            assignments.append(a)
        row([(j, 1) for j in indices], 1, 1)
    if not values:
        return checked(inst, {}, K, B)
    row(list(enumerate(ks)), -np.inf, K)
    row(list(enumerate(bs)), -np.inf, B)
    matrix = coo_matrix((np.array(vv, float), (rr, cc)), shape=(len(bounds_lo), len(values))).tocsc()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected')
        res = milp(
            -np.array(values, float),
            integrality=np.ones(len(values)),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(matrix, bounds_lo, bounds_hi),
            options={'mip_rel_gap': 0.0, 'time_limit': 120, 'threads': 1, 'random_seed': 0},
        )
    if not res.success:
        raise RuntimeError(f'MILP did not prove optimality: {res.message}')
    assignment = {}
    for j, x in enumerate(res.x):
        if x > 0.5:
            assignment.update(assignments[j])
    out = checked(inst, assignment, K, B)
    out['status'] = 'optimal'
    out['n_vars'] = len(values)
    out['n_rows'] = len(bounds_lo)
    return out


def hybrid(inst, K, B, threshold=10, order_mode='temporal'):
    comps = decomposition(inst)
    groups = []
    large = []
    for c in comps:
        if len(c) <= threshold:
            groups.append(frontier(inst, c, K, B, safe=True, width=None, order_mode=order_mode)[0])
        else:
            large.extend(c)
    if not large:
        out = combine(inst, groups, K, B)
        out['n_small_comps'] = len(groups)
        out['n_large_pids'] = 0
        return out
    out = milp_blocks(inst, K, B, groups, large)
    out['n_small_comps'] = len(groups)
    out['n_large_pids'] = len(large)
    return out


def subset(inst, pids):
    return Instance(
        inst.label,
        {p: inst.routes[p] for p in pids},
        {p: inst.weights[p] for p in pids},
        inst.rho,
        {p: inst.old[p] for p in pids},
        inst.contacts,
        inst.meta,
        inst.costs,
    )


def milp_component_frontiers(inst, K, B):
    '''Exact epsilon-constraint local MILP frontiers, then global combination.'''
    fs = []
    calls = 0
    for c in decomposition(inst):
        local = subset(inst, c)
        points = {(0, 0, 0): (0, 0, 0, {})}
        for k in range(1, min(K, len(c)) + 1):
            bound = B
            while bound > 0:
                out = milp_blocks(local, k, bound)
                calls += 1
                if not out['value']:
                    break
                kk, bb, v = out['K'], out['B'], out['value']
                points[(kk, bb, v)] = (kk, bb, v, {p: tuple(r) for p, r in out['assignment'].items()})
                bound = bb - 1
        f = []
        for s in sorted(points.values(), key=lambda x: (x[0], x[1], -x[2])):
            if not any(t[0] <= s[0] and t[1] <= s[1] and t[2] >= s[2] for t in f):
                f.append(s)
        fs.append(f)
    return fs, calls


def greedy(inst, K, B, efficiency=False):
    load = Counter()
    assignment = {}
    k = b = 0
    pairs = [(p, r) for p in inst.pids for r in inst.routes[p]]
    pairs.sort(
        key=lambda x: (
            (-(inst.weights[x[0]] / inst.cost(*x))) if efficiency else -inst.weights[x[0]],
            -inst.weights[x[0]],
            inst.cost(*x),
            x[0],
            x[1],
        )
    )
    for p, r in pairs:
        cost = inst.cost(p, r)
        if p in assignment or k + 1 > K or b + cost > B or any(load[e] + 1 > inst.rho[e] for e in r):
            continue
        assignment[p] = r
        load.update(r)
        k += 1
        b += cost
    return checked(inst, assignment, K, B)
