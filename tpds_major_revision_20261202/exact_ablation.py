"""Exact local frontiers and a width-safe dense DP."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
from numba import njit, prange
from bootstrap import v2
dense_index, pack_nibbles = v2.legacy.dense_index, v2.legacy.pack_nibbles
from parallel_index import run_end, phase_b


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


@njit(nogil=True,cache=True)
def update_dense(prev, nxt, parent, options, ends, k):
    row = nxt[k]
    choices = parent[k]
    deque = np.empty(len(row),np.int32)
    i = 0
    while i < len(options):
        ki,bi,vi = options[i]
        j = ends[i]
        end = min(len(row),prev.shape[1]+options[j-1,1])
        if 0 <= k-ki < prev.shape[0]:
            src = prev[k-ki]
            if j-i < 6:
                for t in range(i,j):
                    _, cost, value = options[t]
                    for y in range(cost,min(len(row),cost+len(src))):
                        x = src[y-cost]
                        if x >= 0 and x+value > row[y]:
                            row[y],choices[y] = x+value,t
            else:
                head = tail = 0
                for y in range(bi,end):
                    hi = y-bi
                    lo = max(0,y-options[j-1,1])
                    while head < tail and deque[head] < lo:
                        head += 1
                    if hi < len(src) and src[hi] >= 0:
                        while head < tail and src[deque[tail-1]]-deque[tail-1] < src[hi]-hi:
                            tail -= 1
                        deque[tail] = hi
                        tail += 1
                    if head < tail:
                        x = deque[head]
                        value = src[x]+vi+y-bi-x
                        if value > row[y]:
                            row[y],choices[y] = value,i+y-bi-x
        i = j


def dense_step(previous,options,nk,nb,token,window):
    nxt = np.full((nk+1,nb+1),-1,np.int32)
    parent = np.empty(nxt.shape,dtype=token.dtype)
    ends = run_end(options) if window else np.arange(1,len(options)+1,dtype=np.int32)
    for k in prange(nk+1):
        update_dense(previous,nxt,parent,options,ends,k)
    return nxt,parent


dense_serial = njit()(dense_step)
dense_parallel = njit(parallel=True,cache=True)(dense_step)


BYTE_LIMIT = 32_000_000_000
CELL_LIMIT = 320_000_000
BUILD_LIMIT = 240


class DensePacked:
    def __init__(self,fronts,k,b,threads,limit=BUILD_LIMIT,mode="window"):
        start = perf_counter()
        self.fronts = [sorted(f,key=lambda x:x[:3]) for f in fronts]
        self.parents = []
        self.widths = []
        nk = nb = projected = 0
        layers = []
        self.frontier_count=sum(map(len,fronts))
        for f in self.fronts:
            nk = min(k,nk+max(x[0] for x in f))
            nb = min(b,nb+max(x[1] for x in f))
            if mode=="naive":
                nk,nb=k,b
            cells = (nk+1)*(nb+1)
            width = (32 if mode in ("naive","crop") or len(f)>65535
                     else 4 if len(f)<=15 else 8 if len(f)<=254 else 16)
            projected += (cells*width+7)//8
            layers.append((nk,nb,width))
        self.projected_bytes = projected + 8*cells
        if self.projected_bytes>BYTE_LIMIT or cells>CELL_LIMIT:
            raise MemoryError(f"dense allocation preflight ({self.projected_bytes} bytes)")
        grid = np.zeros((1,1),np.int32)
        step = dense_serial if threads==1 else dense_parallel
        for f,(nk,nb,width) in zip(self.fronts,layers):
            options = np.asarray([x[:3] for x in f],np.int32)
            grid,parents = step(grid,options,nk,nb,np.empty(0,np.uint32 if width==32 else np.uint16 if width==16 else np.uint8),mode=="window")
            if width==4:
                parents = pack_nibbles(parents)
            self.parents.append(parents)
            self.widths.append(width)
            if perf_counter()-start>limit:
                raise TimeoutError("dense construction time guard")
        self.value,self.cell = dense_index(grid)
        self.strides = [nb+1 for _,nb,_ in layers]
        self.array_bytes = self.value.nbytes+self.cell.nbytes+sum(x.nbytes for x in self.parents)

    def query(self,k,b):
        k,b = min(k,self.value.shape[0]-1),min(b,self.value.shape[1]-1)
        v = int(self.value[k,b])
        k,b = divmod(int(self.cell[k,b]),self.value.shape[1])
        assignment = {}
        layers = zip(reversed(self.fronts),reversed(self.parents),reversed(self.strides),reversed(self.widths))
        for front,parents,stride,width in layers:
            if width==4:
                index = k*stride+b
                j = (int(parents[index//2])>>(4*(index%2))) & 15
            else:
                j = int(parents[k,b])
            a,c,_,plan = front[j]
            k,b = k-a,b-c
            assignment.update(plan)
        assert (k,b)==(0,0)
        return v,assignment


