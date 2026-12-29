# Phase 0 only. Extracted from solver, pilot_core and exact_ablation.
from collections import Counter,defaultdict
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from numba import njit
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


class Guard(RuntimeError): pass

def exact_frontier(inst,comp,K,B,mode='active'):
    start=time.perf_counter();owner=Counter(e for p in comp for e in {e for r in inst.routes[p] for e in r})
    bott={e for e,n in owner.items() if n>inst.rho[e]};order=component_order(inst,comp,bott,'temporal')
    uses=[{e for r in inst.routes[p] for e in r} for p in order]
    past=[set()]
    for u in uses:past.append(past[-1]|u)
    future=[set() for _ in range(len(order)+1)]
    for j in range(len(order)-1,-1,-1):future[j]=future[j+1]|uses[j]
    boundary=[tuple(sorted(bott&past[j]&future[j])) for j in range(len(order)+1)]
    if mode=='full':boundary=[tuple(sorted(bott))]*len(order)+[()]
    previous=boundary[0];states=[(0,0,0,(0,)*len(previous),())];peak=1;generated_total=0
    for j,p in enumerate(order,1):
        if time.perf_counter()-start>2:raise Guard('component_time_2s')
        active=boundary[j];loc={e:i for i,e in enumerate(previous)};gen={}
        options=sorted(inst.routes[p],key=lambda r:(inst.cost(p,r),r))
        for k,b,v,sig,choices in states:
            for idx,r in [(-1,None)]+list(enumerate(options)):
                kn=k+(r is not None);bn=b+(inst.cost(p,r) if r else 0)
                if kn>K or bn>B:continue
                if r and any(sig[loc[e]]+1>inst.rho[e] for e in r if e in loc):continue
                sn=tuple((sig[loc[e]] if e in loc else 0)+int(bool(r) and e in r) for e in active)
                vn=v+(inst.weights[p] if r else 0);key=(kn,bn,sn)
                old=gen.get(key)
                if old is None or vn>old[2]:gen[key]=(kn,bn,vn,sn,choices+(idx,))
            if len(gen)>30000:raise Guard('generated_30000')
            if time.perf_counter()-start>2:raise Guard('component_time_2s')
        groups=defaultdict(list)
        for s in gen.values():groups[s[3]].append(s)
        nxt=[]
        for sig,ss in groups.items():
            # O(m*K) dominance via a Fenwick prefix-max index on B after sorting K.
            ss.sort(key=lambda s:(s[0],s[1],-s[2]))
            tree=[-1]*(B+2)
            for s in ss:
                idx=s[1]+1;best=-1
                while idx:best=max(best,tree[idx]);idx-=idx&-idx
                if best>=s[2]:continue
                nxt.append(s);idx=s[1]+1
                while idx<len(tree):tree[idx]=max(tree[idx],s[2]);idx+=idx&-idx
        generated_total+=len(gen);states=nxt;previous=active;peak=max(peak,len(states))
        if len(states)>6000:raise Guard('states_6000')
    frontier=[]
    for k,b,v,sig,choices in states:
        assignment={}
        for p,idx in zip(order,choices):
            if idx>=0:assignment[p]=sorted(inst.routes[p],key=lambda r:(inst.cost(p,r),r))[idx]
        assert checked(inst,assignment,K,B)['value']==v
        frontier.append((k,b,v,assignment))
    diag=dict(component_size=len(comp),mode=mode,frontier_size=len(frontier),peak_states=peak,
              generated_states=generated_total,max_beta=max(len(bott&past[j]&future[j]) for j in range(len(order)+1)),
              n_bottlenecks=len(bott),time_ms=(time.perf_counter()-start)*1000)
    return frontier,diag

@njit(nogil=True,cache=True)
def local_grid(k,b,width,starts,costs,values,resources,counts,caps):
    grid = np.full((k+1,b+1),-1,np.int32)
    parent = np.zeros(grid.shape,np.int64)
    tasks = len(starts)-1
    next_choice = starts[:-1].copy()-1
    used_k = np.zeros(tasks+1,np.int32)
    used_b = np.zeros(tasks+1,np.int32)
    values_so_far = np.zeros(tasks+1,np.int32)
    codes = np.zeros(tasks+1,np.int64)
    depth = 0
    while depth >= 0:
        if depth == tasks or next_choice[depth] == starts[depth+1]:
            if depth == tasks:
                i,j,v = used_k[depth],used_b[depth],values_so_far[depth]
                if v > grid[i,j]:
                    grid[i,j],parent[i,j] = v,codes[depth]
            depth -= 1
            if depth >= 0:
                old = next_choice[depth]-1
                if old >= starts[depth]:
                    for e in resources[old,:counts[old]]:
                        caps[e] += 1
            continue
        choice = next_choice[depth]
        next_choice[depth] += 1
        take = choice >= starts[depth]
        i,j,v = used_k[depth],used_b[depth],values_so_far[depth]
        code = codes[depth]*width
        if take:
            i += 1
            j += costs[choice]
            if i > k or j > b:
                continue
            good = True
            for e in resources[choice,:counts[choice]]:
                if caps[e] == 0:
                    good = False
                    break
            if not good:
                continue
            for e in resources[choice,:counts[choice]]:
                caps[e] -= 1
            v += values[depth]
            code += choice-starts[depth]+1
        depth += 1
        used_k[depth],used_b[depth],values_so_far[depth],codes[depth] = i,j,v,code
        if depth < tasks:
            next_choice[depth] = starts[depth]-1
    history = np.full(b+2,-1,np.int32)
    rows = []
    for i in range(k+1):
        for j in range(b+1):
            v = grid[i,j]
            if v < 0:
                continue
            at = j+1
            dominated = False
            while at:
                if history[at] >= v:
                    dominated = True
                    break
                at -= at & -at
            if dominated:
                continue
            rows.append((i,j,v,parent[i,j]))
            at = j+1
            while at < len(history):
                if history[at] >= v:
                    break
                history[at] = v
                at += at & -at
    return rows


def exact_fronts(core,inst,k,b,threads):
    def one(comp):
        options = [sorted(inst.routes[p]) for p in comp]
        maximum = max(map(len,options))+1
        k_local = min(k,len(comp))
        b_local = min(b,sum(max(inst.cost(p,r) for r in routes) for p,routes in zip(comp,options)))
        if maximum**len(comp)>2_000_000 or (k_local+1)*(b_local+1)>250_000:
            return core.exact_frontier(inst,comp,k_local,b_local)[0]
        routes = [r for group in options for r in group]
        edges = sorted({e for r in routes for e in r})
        edge_index = {e:i for i,e in enumerate(edges)}
        resources = np.zeros((len(routes),max(map(len,routes))),np.int32)
        for i,r in enumerate(routes):
            resources[i,:len(r)] = [edge_index[e] for e in r]
        starts = np.r_[0,np.cumsum(list(map(len,options)))].astype(np.int32)
        rows = local_grid(k_local,b_local,maximum,starts,
                          np.array([inst.cost(p,r) for p,group in zip(comp,options) for r in group],np.int32),
                          np.array([inst.weights[p] for p in comp],np.int32),resources,
                          np.array(list(map(len,routes)),np.int32),np.array([inst.rho[e] for e in edges],np.int32))
        frontier = []
        for k_i,b_i,v,code in rows:
            witness = {}
            for p,routes in zip(reversed(comp),reversed(options)):
                code,choice = divmod(code,maximum)
                if choice:
                    witness[p] = routes[choice-1]
            frontier.append((k_i,b_i,v,witness))
        return frontier
    components = core.decomposition(inst)
    if threads == 1:
        return [one(c) for c in components]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        return list(pool.map(one,components))


