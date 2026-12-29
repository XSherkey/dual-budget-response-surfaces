"""Parallel frontier compilation with exact handling of contiguous unit-slope runs."""
import numpy as np
from numba import njit, prange
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from time import perf_counter

from dataclasses import dataclass
TICKS_PER_MS = 1_000_000
@njit(inline='always')
def clock_tick():
    return 0  # profile=False. Only host elapsed times used.

def thresholds(upper, epsilon_ppm, height):
    # Positive integer x belongs to [lo, ceil(lo*(1+delta))).
    denominator = 1_000_000 * max(1, height)
    edges = [1]
    while edges[-1] <= upper:
        lo = edges[-1]
        edges.append(lo + (lo * epsilon_ppm + denominator - 1) // denominator)
    return np.asarray(edges, dtype=np.int64)


@njit(cache=True)
def find_label(grid, starts, k, b):
    best = 0
    for j in range(len(starts)-1):
        lo, hi = starts[j], starts[j+1]
        if grid[lo, 0] > k:
            break
        first = lo
        while lo < hi:
            mid = (lo+hi)//2
            if grid[mid,1] <= b:
                lo = mid+1
            else:
                hi = mid
        if lo > first and grid[lo-1, 2] > grid[best, 2]:
            best = lo-1
    return best


@dataclass
class Node:
    table: np.ndarray | None
    children: tuple | None
    left_index: np.ndarray | None = None
    right_index: np.ndarray | None = None
    leaf_order: np.ndarray | None = None
    component: int = -1
    max_k: int = 0
    max_b: int = 0
    upper: int = 0


@njit(cache=True)
def offsets(table, kmax):
    positions = np.zeros(kmax+2, np.int32)
    i = 0
    for k in range(kmax+1):
        positions[k] = i
        while i<len(table) and table[i,0]==k:
            i+=1
    positions[kmax+1]=i
    return positions


@njit(nogil=True, cache=True)
def run_end(table):
    ends = np.arange(1, len(table)+1, dtype=np.int32)
    for i in range(len(table)-2, -1, -1):
        if (table[i+1,0] == table[i,0] and table[i+1,1] == table[i,1]+1
                and table[i+1,2] == table[i,2]+1):
            ends[i] = ends[i+1]
    return ends


@njit(inline="always")
def prefer(cost, value, i, j, oldcost, oldvalue, oldi, oldj):
    return (cost < oldcost or (cost == oldcost and (value > oldvalue
            or (value == oldvalue and (i < oldi or (i == oldi and j < oldj))))))


@njit(nogil=True, cache=True)
def row(k, left, right, ls, rs, le, re, bm, bucket_of, edges, dest, runs):
    work = 0
    for kl in range(max(0,k-(len(rs)-2)), min(k,len(ls)-2)+1):
        kr = k-kl
        il, zl = ls[kl], ls[kl+1]
        ir, zr = rs[kr], rs[kr+1]
        if il == zl or ir == zr:
            continue
        while il < zl:
            lc, lv = left[il,1], left[il,2]
            if lc + right[ir,1] > bm:
                break
            nl = le[il] if runs else il+1
            j = ir
            while j < zr:
                cost = lc + right[j,1]
                if cost > bm:
                    break
                value = lv + right[j,2]
                nr = re[j] if runs else j+1
                extent = min(bm-cost, nl-il-1 + nr-j-1)
                q = bucket_of[value]
                qlast = bucket_of[value+extent]
                for bucket in range(q, qlast+1):
                    jump = max(0, (edges[bucket-1] if bucket else 0)-value)
                    di = max(0, jump-(nr-j-1))
                    l, r = il+di, j+jump-di
                    c, v = cost+jump, value+jump
                    if prefer(c,v,l,r,dest[bucket,0],dest[bucket,1],dest[bucket,2],dest[bucket,3]):
                        dest[bucket,0], dest[bucket,1] = c,v
                        dest[bucket,2], dest[bucket,3] = l,r
                work += 1
                j = nr
            il = nl
    return work


def phase_a(left, right, ls, rs, le, re, bm, bucket_of, edges, nk, runs):
    reps = np.full((nk+1,len(edges),4), 2147483647, np.int32)
    work = np.zeros(nk+1,np.int64)
    for k in prange(nk+1):
        work[k] = row(k,left,right,ls,rs,le,re,bm,bucket_of,edges,reps[k],runs)
    return reps,work.sum()


serial_a = njit(nogil=True,cache=True)(phase_a)



@njit(nogil=True, cache=True)
def phase_b(reps,bm,indices=None,lengths=None,tree=None,k_base=0):
    if tree is None:
        tree = np.full(bm+2,-1,np.int32)
    out = np.empty((reps.shape[0]*reps.shape[1],3),np.int32)
    links = np.empty((len(out),2),np.int32)
    n = 0
    for k in range(len(reps)):
        current = reps[k]
        # Bucket order implies strictly increasing value. A later bucket can only
        # dominate an earlier bucket at the same or lower cost, so sort by cost.
        if indices is None:
            active = np.flatnonzero(current[:,0] < 2147483647)
            keys = current[active,0].astype(np.int64)*len(current)+len(current)-active
            order = active[np.argsort(keys)].astype(np.int32)
        else:
            order = indices[k,:lengths[k]]
        for j in order:
            b,v,i,r = current[j]
            idx = b+1
            dominated = False
            while idx:
                if tree[idx] >= v:
                    dominated = True
                    break
                idx -= idx & -idx
            if dominated:
                continue
            out[n,0],out[n,1],out[n,2] = k+k_base,b,v
            links[n,0],links[n,1] = i,r
            n += 1
            idx = b+1
            while idx < len(tree):
                if tree[idx] >= v:
                    break
                tree[idx] = v
                idx += idx & -idx
    return out[:n].copy(),links[:n].copy()


@njit(nogil=True,cache=True)
def estimate_rows(ls,rs,nk):
    weights = np.zeros(nk+1,np.int64)
    for l in range(len(ls)-1):
        for r in range(min(nk-l+1,len(rs)-1)):
            weights[l+r] += np.int64(ls[l+1]-ls[l])*(rs[r+1]-rs[r])
    return weights


def assigned_rows(weights,threads,lpt):
    n = len(weights)
    if not lpt:
        order = np.arange(n,dtype=np.int32)
        bounds = np.array([p*(n//threads)+min(p,n%threads) for p in range(threads+1)],np.int32)
        return order,bounds
    import heapq
    load = [(0,i) for i in range(threads)]
    buckets = [[] for _ in load]
    for k in np.argsort(-weights,kind="stable"):
        work,tid = heapq.heappop(load)
        buckets[tid].append(k)
        heapq.heappush(load,(work+max(1,int(weights[k])),tid))
    return (np.array([k for xs in buckets for k in xs],np.int32),
            np.r_[0,np.cumsum(list(map(len,buckets)))].astype(np.int32))


def scheduled_a(left,right,ls,rs,le,re,bm,values,edges,nk,order,bounds,sort_rows,k_base=0,runs=True,profile=False):
    reps = np.empty((nk+1,len(edges),4),np.int32)
    indices = np.empty((nk+1,len(edges)),np.int32)
    lengths = np.zeros(nk+1,np.int32)
    counts = np.zeros(len(bounds)-1,np.int64)
    times=np.zeros((len(counts),4),np.int64)
    for worker in prange(len(counts)):
        entered=clock_tick() if profile else 0
        sort_ticks=0
        count = 0
        for pos in range(bounds[worker],bounds[worker+1]):
            k = order[pos]
            reps[k,:,0] = 2147483647
            count += row(k+k_base,left,right,ls,rs,le,re,bm,values,edges,reps[k],runs)
            if sort_rows:
                ts=clock_tick() if profile else 0
                active = np.flatnonzero(reps[k,:,0] < 2147483647)
                keys = reps[k,active,0].astype(np.int64)*len(edges)+len(edges)-active
                length = len(active)
                indices[k,:length] = active[np.argsort(keys)]
                lengths[k] = length
                if profile:
                    sort_ticks+=clock_tick()-ts
        counts[worker] = count
        if profile:
            times[worker,0]=entered
            times[worker,1]=clock_tick()
            times[worker,2]=sort_ticks
    return reps,indices,lengths,counts,times


scheduled_serial = njit(nogil=True)(scheduled_a)
scheduled_parallel = njit(nogil=True,parallel=True,cache=True)(scheduled_a)


@njit(nogil=True,cache=True)
def lookup(edges, upper):
    table = np.empty(upper+1,np.int32)
    bucket = 0
    for v in range(upper+1):
        while edges[bucket] <= v:
            bucket += 1
        table[v] = bucket
    return table


@njit(nogil=True,cache=True)
def trim_leaf(ordered, bucket_of, bins, bm):
    reps = np.full((ordered[-1,0]+1,bins,4),2147483647,np.int32)
    for i in range(len(ordered)):
        k,b,v = ordered[i]
        j = bucket_of[v]
        if prefer(b,v,i,0,reps[k,j,0],reps[k,j,1],reps[k,j,2],reps[k,j,3]):
            reps[k,j,0],reps[k,j,1],reps[k,j,2],reps[k,j,3] = b,v,i,0
    return phase_b(reps,bm)


def compact(index, count):
    return index.astype(np.uint16 if count <= 65536 else np.uint32)


BATCH_TRIGGER = 13_000_000


def worker_profile(times,counts,weights,order,bounds,start,end):
    finish=times[:,1].max()
    return dict(pair_count=counts.tolist(),
                estimated=[int(weights[order[a:b]].sum()) for a,b in zip(bounds,bounds[1:])],
                active_ms=((times[:,1]-times[:,0])/TICKS_PER_MS).tolist(),
                sorting_ms=(times[:,2]/TICKS_PER_MS).tolist(),
                wait_proxy_ms=((finish-times[:,1])/TICKS_PER_MS).tolist(),
                dispatch_and_barrier_ms=max(0.,(end-start)*1000-(finish-times[:,0].min())/TICKS_PER_MS))


class ParallelIndex:
    def __init__(self,fronts,k,b,ppm,block,threads,runs=True,period=None,lpt=True,sort_rows=True,shape="hybrid",profile=False,internal=False,trigger=250000):
        assert not profile
        self.joins=[]
        if shape=="balanced":
            block=len(fronts)
        elif shape=="chain":
            block=1
        self.worker_profiles=[]
        self.max_labels=0
        self.max_untrimmed=0
        self.max_buffer_slots=0
        self.fronts = fronts
        self.nodes = []
        self.work = 0
        self.phase_a_s = self.phase_b_s = self.block_s = 0.
        self.block = block
        m = len(fronts)
        self.height = 1 + (min(m,block)-1).bit_length() + ceil(m/block)-1
        steps = ceil(m/block)-1
        self.trim_count = (ceil(steps/period) if steps else 0) if period else self.height
        self.period = period
        self.partition_ms = 0.
        self.max_worker_fraction = 0.
        if period:
            self.height = max(1,self.trim_count)
        self.leaf_sizes = []
        self.retained_leaf_sizes = []
        leaves = []
        for i,f in enumerate(fronts):
            points = np.asarray([x[:3] for x in f if x[0]<=k and x[1]<=b],np.int32)
            original = np.asarray([j for j,x in enumerate(f) if x[0]<=k and x[1]<=b],np.int32)
            order = np.lexsort((-points[:,2],points[:,1],points[:,0]))
            ordered = points[order]
            upper = int(ordered[:,2].max())
            edges = thresholds(upper,ppm,self.height)
            if period or ppm==0:
                table,owner = ordered,original[order]
            else:
                table, choices = trim_leaf(ordered,lookup(edges,upper),len(edges),int(ordered[:,1].max()))
                owner = original[order[choices[:,0]]]
            leaves.append(Node(table,None,leaf_order=compact(owner,len(f)),component=i,
                               max_k=int(table[-1,0]),max_b=int(table[:,1].max()),upper=upper))
            self.leaf_sizes.append(len(ordered))
            self.retained_leaf_sizes.append(len(table))
        self.leaf_bytes = sum(n.leaf_order.nbytes for n in leaves)

        def join(left,right,spine=False,trim=False):
            lt,rt = left.table,right.table
            km = min(k,left.max_k+right.max_k)
            bm = min(b,left.max_b+right.max_b)
            upper = left.upper+right.upper
            approximate = ppm>0 and (trim or not period)
            edges = thresholds(upper,ppm,self.height) if approximate else np.arange(1,upper+2,dtype=np.int64)
            if bm>2_000_000 or upper>2_000_000 or (km+1)*len(edges)>100_000_000:
                raise MemoryError("parallel representative table guard")
            start = perf_counter()
            ls,rs = offsets(lt,left.max_k),offsets(rt,right.max_k)
            le,re = run_end(lt),run_end(rt)
            values = lookup(edges,upper) if approximate else np.arange(upper+1,dtype=np.int32)
            slots=(km+1)*len(edges)
            if slots>BATCH_TRIGGER:
                slots=max(1,(BATCH_TRIGGER//2)//len(edges))*len(edges)
            span_records=[]
            partition = 0.
            concentration = 0.
            if (km+1)*len(edges)>BATCH_TRIGGER:
                weights = estimate_rows(ls,rs,km)
                tree = np.full(bm+2,-1,np.int32)
                tables,backlinks = [],[]
                work = stage_a = stage_b = 0
                row_limit = max(1,(BATCH_TRIGGER//2)//len(edges))
                for k_base in range(0,km+1,row_limit):
                    k_end = min(km+1,k_base+row_limit)
                    before = perf_counter()
                    n_workers = threads if spine else 1
                    order,bounds = assigned_rows(weights[k_base:k_end],n_workers,lpt)
                    accum = scheduled_parallel if n_workers>1 else scheduled_serial
                    reps,indices,lengths,counts,times = accum(lt,rt,ls,rs,le,re,bm,values,edges,k_end-k_base-1,
                                                        order,bounds,True,k_base,runs,profile)
                    middle = perf_counter()
                    if profile:
                        span_records.append(worker_profile(times,counts,weights[k_base:k_end],order,bounds,before,middle))
                    sub_table,sub_links = phase_b(reps,bm,indices,lengths,tree,k_base)
                    tables.append(sub_table)
                    backlinks.append(sub_links)
                    work += counts.sum()
                    stage_a += middle-before
                    stage_b += perf_counter()-middle
                    del reps,indices,lengths
                table,links = np.concatenate(tables),np.concatenate(backlinks)
                mid = start+stage_a
            elif spine and (threads>1 or profile):
                t = perf_counter()
                weights=estimate_rows(ls,rs,km)
                order,bounds = assigned_rows(weights,threads,lpt)
                partition = (perf_counter()-t)*1000
                reps,indices,lengths,counts,times = scheduled_parallel(lt,rt,ls,rs,le,re,bm,values,edges,km,
                                                                order,bounds,sort_rows,0,runs,profile)
                work = counts.sum()
                concentration = counts.max()/work if work else 0.
                mid = perf_counter()
                if profile:
                    span_records.append(worker_profile(times,counts,weights,order,bounds,t,mid))
                table,links = phase_b(reps,bm,indices,lengths) if sort_rows else phase_b(reps,bm)
            else:
                reps,work = serial_a(lt,rt,ls,rs,le,re,bm,values,edges,km,runs)
                mid = perf_counter()
                table,links = phase_b(reps,bm)
            node = Node(table,(left,right),compact(links[:,0],len(lt)),compact(links[:,1],len(rt)),
                        max_k=int(table[-1,0]),max_b=int(table[:,1].max()),upper=upper)
            left.table = right.table = None
            return node,int(work),mid-start,perf_counter()-mid,partition,concentration,slots,approximate,span_records

        def record(result, spine):
            node,work,stage_a,stage_b,partition,concentration,slots,approximate,span_records = result
            self.joins.append((work,stage_a*1000,stage_b*1000,len(node.table),bool(spine and threads>1)))
            self.worker_profiles.extend(span_records)
            self.max_buffer_slots=max(self.max_buffer_slots,slots)
            self.max_labels=max(self.max_labels,len(node.table))
            if not approximate:
                self.max_untrimmed=max(self.max_untrimmed,len(node.table))
            self.nodes.append(node)
            self.work += work
            self.partition_ms += partition
            self.max_worker_fraction = max(self.max_worker_fraction,concentration)
            if spine:
                self.phase_a_s += stage_a
                self.phase_b_s += stage_b
            return node

        start = perf_counter()
        blocks = [leaves[i:i+block] for i in range(0,m,block)]
        if block > 1:
            with ThreadPoolExecutor(max_workers=threads) as pool:
                while any(len(chunk)>1 for chunk in blocks):
                    next_blocks = []
                    large = []
                    futures = []
                    for chunk in blocks:
                        group = []
                        for j in range(0,len(chunk)-1,2):
                            x,y=chunk[j:j+2]
                            if internal and threads>1 and len(x.table)*len(y.table)>=trigger:
                                future=object()
                                large.append((future,x,y))
                            else:
                                future=pool.submit(join,x,y)
                                futures.append(future)
                            group.append(future)
                        if len(chunk)%2:
                            group.append(chunk[-1])
                        next_blocks.append(group)
                    results = {future:record(future.result(),False) for future in futures}
                    for key,x,y in large:
                        results[key]=record(join(x,y,True),True)
                    blocks = [[results.get(x,x) if not isinstance(x,Node) else x for x in group]
                              for group in next_blocks]
        self.block_s = perf_counter()-start
        root = blocks[0][0]
        for step,chunk in enumerate(blocks[1:],1):
            trim = period and (step%period==0 or step==steps)
            root = record(join(root,chunk[0],True,bool(trim)),True)
        self.root = root
        self.root_labels=len(root.table)
        self.rows = np.r_[0,np.flatnonzero(np.diff(root.table[:,0]))+1,len(root.table)].astype(np.int32)
        self.array_bytes = (root.table.nbytes+self.rows.nbytes+self.leaf_bytes
                            +sum(n.left_index.nbytes+n.right_index.nbytes for n in self.nodes))

    def query(self,k,b):
        ix = int(find_label(self.root.table,self.rows,k,b))
        value = int(self.root.table[ix,2])
        assignment = {}
        stack = [(self.root,ix)]
        while stack:
            # The left spine can contain hundreds of components.
            node,index = stack.pop()
            if node.children is None:
                assignment.update(self.fronts[node.component][node.leaf_order[index]][3])
            else:
                stack.append((node.children[0],node.left_index[index]))
                stack.append((node.children[1],node.right_index[index]))
        return value,assignment

