"""Integer skyline joins, geometric trimming and lossless block checkpoints."""
from dataclasses import dataclass
from heapq import heappop, heappush, heapreplace
from math import ceil, isqrt
from time import perf_counter

import numpy as np
from numba import njit

GRID_LIMIT = 12_000_000
WORK_LIMIT = 600_000_000
LABEL_LIMIT = 5_000_000
TIME_LIMIT = 22


def thresholds(upper, epsilon_ppm, height):
    # Positive integer x belongs to [lo, ceil(lo*(1+delta))).
    denominator = 1_000_000 * max(1, height)
    edges = [1]
    while edges[-1] <= upper:
        lo = edges[-1]
        edges.append(lo + (lo * epsilon_ppm + denominator - 1) // denominator)
    return np.asarray(edges, dtype=np.int64)


@njit(cache=True)
def lower_bound(array, length, x):
    lo, hi = 0, length
    while lo < hi:
        mid = (lo + hi) // 2
        if array[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def merge(left, right, k_limit, b_limit, edges, work_limit, label_limit):
    """Merge sorted translated streams. Keys are ordered (count, cost)."""
    swap = len(left) < len(right)
    base, offsets = (right, left) if swap else (left, right)
    heap = [(np.int64(0), np.int64(0), np.int64(0))]
    heap.pop()
    for j in range(len(offsets)):
        heappush(heap, (np.int64(offsets[j, 0]) * (b_limit + 1) + offsets[j, 1], j, 0))
    out = np.empty((1024, 3), np.int32)
    links = np.empty((1024, 2), np.int32)
    # Projection of retained labels on (cost, value). Increasing in both.
    # Array insertion is implemented explicitly to expose its actual cost.
    costs = np.empty(256, np.int32)
    values = np.empty_like(costs)
    size = length = n = edits = 0
    last_k = last_bucket = -1
    while heap:
        key = heap[0][0]
        k = key // (b_limit + 1)
        if k > k_limit:
            break
        b = key % (b_limit + 1)
        best = -1
        a = z = 0
        while heap and heap[0][0] == key:
            _, j, i = heap[0]
            v = base[i, 2] + offsets[j, 2]
            if v > best:
                best, a, z = v, i, j
            n += 1
            if n > work_limit:
                return out[:0], links[:0], n, edits, 1
            i += 1
            # Skip the remainder of an infeasible cost suffix in this count row.
            if i < len(base) and base[i, 1] + offsets[j, 1] > b_limit:
                prev_k = base[i, 0]
                lo, hi = i, len(base)
                while lo < hi:
                    mid = (lo + hi) // 2
                    if base[mid, 0] <= prev_k:
                        lo = mid + 1
                    else:
                        hi = mid
                i = lo
            # A translated stream can have several rows with no feasible cost.
            while i < len(base) and base[i, 1] + offsets[j, 1] > b_limit:
                i += 1
            if i < len(base) and base[i, 0] + offsets[j, 0] <= k_limit:
                shifted = np.int64(base[i, 0] + offsets[j, 0]) * (b_limit + 1) + base[i, 1] + offsets[j, 1]
                heapreplace(heap, (shifted, j, i))
            else:
                heappop(heap)
        pos = lower_bound(costs, size, b)
        equal = pos < size and costs[pos] == b
        pred = pos if equal else pos - 1
        if pred >= 0 and values[pred] >= best:
            continue
        bucket = (np.searchsorted(edges, best, side="right") - 1) if len(edges) else best
        if len(edges) and last_k == k and last_bucket == bucket:
            continue
        last_k, last_bucket = k, bucket
        if length == label_limit:
            return out[:0], links[:0], n, edits, 2
        if length == len(out):
            new_len = min(label_limit, 2 * len(out))
            new_out = np.empty((new_len, 3), np.int32)
            new_links = np.empty((new_len, 2), np.int32)
            new_out[:length] = out
            new_links[:length] = links
            out, links = new_out, new_links
        out[length] = (k, b, best)
        links[length] = (z, a) if swap else (a, z)
        length += 1
        end = pos
        while end < size and values[end] <= best:
            end += 1
        new_size = size + 1 - (end - pos)
        if new_size > len(costs):
            new_costs = np.empty(2 * len(costs), np.int32)
            new_values = np.empty_like(new_costs)
            new_costs[:size] = costs
            new_values[:size] = values
            costs, values = new_costs, new_values
        if end == pos:
            for q in range(size - 1, end - 1, -1):
                costs[q + 1], values[q + 1] = costs[q], values[q]
            edits += size - end
        elif end > pos + 1:
            for q in range(end, size):
                costs[q - end + pos + 1], values[q - end + pos + 1] = costs[q], values[q]
            edits += size - end
        costs[pos], values[pos] = b, best
        size = new_size
    return out[:length].copy(), links[:length].copy(), n, edits, 0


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


class StreamingIndex:
    def __init__(self, fronts, k, b, epsilon_ppm=0, balanced=False):
        self.fronts = fronts
        self.k, self.b = k, b
        self.height = (len(fronts)-1).bit_length() if balanced else len(fronts)-1
        self.deadline = perf_counter()+TIME_LIMIT
        self.nodes = []
        self.generated = self.envelope_moves = 0
        self.max_output = 0
        self.epsilon_ppm = epsilon_ppm
        leaves = []
        for i, front in enumerate(fronts):
            table = np.array([t[:3] for t in front], np.int32)
            order = np.lexsort((-table[:,2],table[:,1],table[:,0])).astype(np.int32)
            sorted_table = table[order]
            leaves.append(Node(sorted_table,None,leaf_order=order,component=i,
                               max_k=int(table[:,0].max()),max_b=int(table[:,1].max()),upper=int(table[:,2].max())))
        if balanced:
            while len(leaves)>1:
                leaves = [self.join(leaves[i],leaves[i+1]) if i+1<len(leaves) else leaves[i]
                          for i in range(0,len(leaves),2)]
            root = leaves[0]
        else:
            root = leaves[0]
            for node in leaves[1:]:
                root = self.join(root,node)
        self.root = root
        self.starts = np.r_[0,np.flatnonzero(np.diff(root.table[:,0]))+1,len(root.table)].astype(np.int32)
        self.array_bytes = self.starts.nbytes+root.table.nbytes + sum(
            node.leaf_order.nbytes if node.children is None else node.left_index.nbytes+node.right_index.nbytes
            for node in (*self.nodes, *leaves) if node.children is not None or node.leaf_order is not None
        )
        # In chain mode, leaves is the full set. In tree mode internal nodes
        # own all original leaf orders and the root appears in self.nodes.
        if balanced and len(self.nodes):
            def leaf_bytes(node):
                return node.leaf_order.nbytes if node.children is None else sum(leaf_bytes(x) for x in node.children)
            self.array_bytes = self.starts.nbytes+root.table.nbytes+leaf_bytes(root)+sum(
                n.left_index.nbytes+n.right_index.nbytes for n in self.nodes)

    def join(self, left, right):
        if perf_counter()>self.deadline:
            raise TimeoutError("stream build time")
        max_k = min(self.k,left.max_k+right.max_k)
        max_b = min(self.b,left.max_b+right.max_b)
        upper = left.upper+right.upper
        edges = thresholds(upper,self.epsilon_ppm,self.height) if self.epsilon_ppm else np.empty(0,np.int64)
        grid, links, count, edits, status = merge(
            left.table,right.table,max_k,max_b,edges,WORK_LIMIT-self.generated,LABEL_LIMIT)
        self.generated += count
        self.envelope_moves += edits
        if status:
            raise MemoryError("stream candidate work limit" if status==1 else "stream output label limit")
        assert len(grid) and tuple(grid[0])==(0,0,0)
        left_type = np.uint16 if len(left.table)<=65536 else np.uint32
        right_type = np.uint16 if len(right.table)<=65536 else np.uint32
        node = Node(grid,(left,right),links[:,0].astype(left_type),links[:,1].astype(right_type),
                    max_k=max_k,max_b=max_b,upper=upper)
        self.max_output=max(self.max_output,len(grid))
        self.nodes.append(node)
        left.table = right.table = None
        return node

    def query(self,k,b):
        idx = int(find_label(self.root.table,self.starts,k,b))
        value = int(self.root.table[idx,2])
        stack = [(self.root,idx)]
        assignment = {}
        while stack:
            node, j = stack.pop()
            if node.children is None:
                assignment.update(self.fronts[node.component][int(node.leaf_order[j])][3])
            else:
                stack.append((node.children[1],int(node.right_index[j])))
                stack.append((node.children[0],int(node.left_index[j])))
        return value,assignment


@njit(cache=True)
def values_only(previous, options, nk, nb):
    grid = np.full((nk+1,nb+1), -1, np.int32)
    for t in range(len(options)):
        dk,db,value = options[t]
        for i in range(min(previous.shape[0],nk+1-dk)):
            for j in range(min(previous.shape[1],nb+1-db)):
                if previous[i,j]>=0:
                    grid[i+dk,j+db]=max(grid[i+dk,j+db],previous[i,j]+value)
    return grid


class CheckpointIndex:
    def __init__(self, fronts,k,b,dense_index,dense_step):
        import zlib
        self.fronts=fronts
        self.options=[np.asarray([r[:3] for r in f],np.int32) for f in fronts]
        self.shapes=[(0,0)]
        self.checkpoints={}
        self.dense_step=dense_step
        self.segment=ceil(len(fronts)/max(1,isqrt(len(fronts))))
        grid=np.zeros((1,1),np.int32)
        started=perf_counter()
        for i,f in enumerate(self.options):
            nk=min(k,grid.shape[0]-1+int(f[:,0].max()))
            nb=min(b,grid.shape[1]-1+int(f[:,1].max()))
            if (nk+1)*(nb+1)>GRID_LIMIT:
                raise MemoryError("checkpoint grid limit")
            grid=values_only(grid,f,nk,nb)
            self.shapes.append((nk,nb))
            if (i+1)%self.segment==0 and i+1<len(fronts):
                dtype=np.int16 if int(grid.max())<=32767 else np.int32
                self.checkpoints[i+1]=(np.dtype(dtype).str,zlib.compress(grid.astype(dtype),1))
            if perf_counter()-started>TIME_LIMIT:
                raise TimeoutError("checkpoint build time")
        self.value,self.cell=dense_index(grid)
        self.array_bytes=self.value.nbytes+self.cell.nbytes+sum(len(x[1]) for x in self.checkpoints.values())

    def query(self,k,b):
        import zlib
        width=self.value.shape[1]
        k,b=min(k,self.value.shape[0]-1),min(b,width-1)
        optimum=int(self.value[k,b])
        k,b=divmod(int(self.cell[k,b]),width)
        end=len(self.fronts)
        assignment={}
        while end>0 and k>0:
            start=(end-1)//self.segment*self.segment
            if start==0:
                grid=np.zeros((1,1),np.int32)
            else:
                dtype,payload=self.checkpoints[start]
                nk,nb=self.shapes[start]
                grid=np.frombuffer(zlib.decompress(payload),dtype=dtype).reshape(nk+1,nb+1)[:k+1,:b+1].astype(np.int32)
            parents=[]
            for i in range(start,end):
                nk,nb=self.shapes[i+1]
                grid,parent=self.dense_step(grid,self.options[i],min(k,nk),min(b,nb))
                parents.append(parent)
            for i,parent in zip(range(end-1,start-1,-1),reversed(parents)):
                choice=int(parent[k,b])
                dk,db,_,plan=self.fronts[i][choice]
                assignment.update(plan)
                k,b=k-dk,b-db
            end=start
        assert k==0 and b==0
        return optimum,assignment
