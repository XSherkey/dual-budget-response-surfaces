"""Exact budget indexes with feasible assignment reconstruction."""
from time import perf_counter
import numpy as np
from numba import njit

NEG = -1


@njit(cache=True)
def dense_step(previous, options, nk, nb):
    nxt = np.full((nk + 1, nb + 1), NEG, np.int32)
    parent = np.full(nxt.shape, 255, np.uint8)
    for t in range(len(options)):
        ki, bi, vi = options[t]
        for k in range(min(previous.shape[0], nk + 1 - ki)):
            for b in range(min(previous.shape[1], nb + 1 - bi)):
                v = previous[k, b]
                if v >= 0 and v + vi > nxt[k+ki, b+bi]:
                    nxt[k+ki, b+bi] = v + vi
                    parent[k+ki, b+bi] = t
    return nxt, parent


@njit(cache=True)
def dense_index(grid):
    k_max, b_max = grid.shape
    cell = np.empty(grid.shape, np.int32)
    value = grid.copy()
    for k in range(k_max):
        for b in range(b_max):
            cell[k, b] = k * b_max + b
            if k and value[k-1, b] > value[k, b]:
                value[k, b] = value[k-1, b]
                cell[k, b] = cell[k-1, b]
            if b and value[k, b-1] > value[k, b]:
                value[k, b] = value[k, b-1]
                cell[k, b] = cell[k, b-1]
    return value, cell


@njit(cache=True)
def sparse_merge(prev, options, kmax, bmax, bucket_width):
    # Candidate volume depends on frontier sizes, not the budget magnitudes.
    candidates = np.empty((len(prev)*len(options), 4), np.int64)
    keys = np.empty(len(candidates), np.int64)
    n = 0
    for i in range(len(prev)):
        k, b, v = prev[i]
        for t in range(len(options)):
            ki, bi, vi = options[t]
            if k + ki <= kmax and b + bi <= bmax:
                candidates[n, 0] = k + ki
                candidates[n, 1] = b + bi
                candidates[n, 2] = v + vi
                candidates[n, 3] = (i << 8) + t
                keys[n] = (k + ki) * (bmax + 1) + b + bi
                n += 1
    order = np.argsort(keys[:n])
    # Compress actual b coordinates so the skyline index is independent of bmax.
    coords = np.unique(candidates[:n, 1])
    tree = np.full(len(coords)+1, -1, np.int32)
    buffer = np.empty((n, 3), np.int32)
    back = np.empty((n, 2), np.int32)
    length = 0
    last_k = -1
    last_bucket = -1
    j = 0
    while j < n:
        best = order[j]
        j += 1
        while j < n and keys[order[j]] == keys[best]:
            other = order[j]
            if (candidates[other, 2] > candidates[best, 2]
                    or (candidates[other, 2] == candidates[best, 2] and candidates[other, 3] < candidates[best, 3])):
                best = other
            j += 1
        k, b, v, code = candidates[best]
        # Fenwick sweep includes earlier k rows and smaller b in this row.
        idx = np.searchsorted(coords, b) + 1
        cursor = idx
        bound = -1
        while cursor:
            bound = max(bound, tree[cursor])
            cursor -= cursor & -cursor
        if bound >= v:
            continue
        # Same-count retained values increase with b. A bucket's first
        # survivor is feasible at every budget for a later member.
        bucket = v // bucket_width
        if k == last_k and bucket == last_bucket:
            continue
        last_k, last_bucket = k, bucket
        buffer[length, 0] = k
        buffer[length, 1] = b
        buffer[length, 2] = v
        back[length, 0] = code >> 8
        back[length, 1] = code & 255
        length += 1
        while idx < len(tree):
            tree[idx] = max(tree[idx], v)
            idx += idx & -idx
    return buffer[:length].copy(), back[:length].copy(), n


@njit(cache=True)
def lookup_sparse(front, offsets, k, b):
    best = 0
    # Counts are indexed by a compressed list of present values in the wrapper.
    for row in range(len(offsets)-1):
        left, right = offsets[row], offsets[row+1]
        if front[left,0] > k:
            break
        lo, hi = left, right
        while lo < hi:
            mid = (lo+hi)//2
            if front[mid,1] <= b:
                lo = mid+1
            else:
                hi = mid
        if lo > left and front[lo-1,2] > front[best,2]:
            best = lo-1
    return best


def pack_nibbles(array):
    flat = array.reshape(-1)
    # Code 15 is reserved for an unreachable cell.
    out = (flat[::2] & 15).copy()
    out[:len(flat)//2] |= (flat[1::2] & 15) << 4
    return out


class BudgetIndex:
    def __init__(self, fronts, kmax, bmax, mode, guard=8, epsilon_percent=1):
        self.parents = []
        self.fronts = fronts
        self.mode = mode
        self.layer_sizes = []
        global_start = perf_counter()
        self.kmax = min(kmax, sum(max(o[0] for o in f) for f in fronts))
        self.bmax = min(bmax, sum(max(o[1] for o in f) for f in fronts))
        options = [np.asarray([row[:3] for row in f], dtype=np.int32) for f in fronts]
        assert all(len(f) < 255 for f in fronts), "one-byte choice encoding overflow"
        # Fixed additive loss budget, sufficient for every envelope query.
        # The upper bound is evaluable before serving any queries.
        self.upper_bound = sum(max(o[2] for o in f) for f in fronts)
        self.loss_budget = self.upper_bound * epsilon_percent // 100 if mode == "approx" else 0
        per_stage, remainder = divmod(self.loss_budget, len(fronts))
        if mode.startswith("dense"):
            grid = np.zeros((1,1), np.int32)
            for f in options:
                nk = min(self.kmax, grid.shape[0]-1+int(f[:,0].max()))
                nb = min(self.bmax, grid.shape[1]-1+int(f[:,1].max()))
                if (nk+1)*(nb+1) > 12_000_000:
                    raise MemoryError("dense candidate grid guard")
                grid, parent = dense_step(grid, f, nk, nb)
                width = 32 if mode == "dense_parent32" else 4 if len(f) <= 15 else 8
                stored = parent.astype(np.int32) if width == 32 else pack_nibbles(parent) if width == 4 else parent
                self.parents.append((stored, nb+1, width))
                self.layer_sizes.append(grid.size)
                if perf_counter()-global_start > guard:
                    raise TimeoutError("merge-time guard")
            self.value, self.cell = dense_index(grid)
            self.array_bytes = self.value.nbytes + self.cell.nbytes + sum(p.nbytes for p,_,_ in self.parents)
        else:
            self.front = np.zeros((1,3), np.int32)
            self.candidates_generated = 0
            for i,f in enumerate(options):
                if len(self.front)*len(f) > 2_000_000:
                    raise MemoryError("sparse candidate buffer guard")
                allowance = per_stage + int(i >= len(options)-remainder)
                self.front, parent, n = sparse_merge(self.front, f, self.kmax, self.bmax, allowance+1)
                self.candidates_generated += n
                self.layer_sizes.append(len(self.front))
                if mode == "sparse_split":
                    encoded = parent
                else:
                    assert len(parent) < (1 << 24) and int(parent[:,0].max()) < (1 << 24)
                    encoded = (parent[:,0].astype(np.uint32) << 8) | parent[:,1].astype(np.uint32)
                self.parents.append(encoded)
                if perf_counter()-global_start > guard:
                    raise TimeoutError("merge-time guard")
            self.offsets = np.r_[0, np.flatnonzero(np.diff(self.front[:,0]))+1, len(self.front)].astype(np.int32)
            self.array_bytes = self.front.nbytes + self.offsets.nbytes + sum(p.nbytes for p in self.parents)

    def query(self, k, b):
        assignment = {}
        if self.mode.startswith("dense"):
            k = min(k, self.value.shape[0]-1)
            b = min(b, self.value.shape[1]-1)
            value = int(self.value[k,b])
            k,b = divmod(int(self.cell[k,b]), self.value.shape[1])
            for f,(parent, stride, width) in zip(reversed(self.fronts), reversed(self.parents)):
                flat = k*stride+b
                if width != 4:
                    choice = int(parent[k,b])
                else:
                    choice = (int(parent[flat//2]) >> (4*(flat%2))) & 15
                ki,bi,_,a = f[choice]
                assignment.update(a)
                k -= ki
                b -= bi
            assert k == b == 0
        else:
            idx = int(lookup_sparse(self.front, self.offsets, k,b))
            value = int(self.front[idx,2])
            for f,parent in zip(reversed(self.fronts), reversed(self.parents)):
                if self.mode == "sparse_split":
                    idx, choice = map(int, parent[idx])
                else:
                    idx, choice = divmod(int(parent[idx]),256)
                assignment.update(f[choice][3])
            assert idx == 0
        return value, assignment


def warmup():
    fronts = [[(0,0,0,{}), (1,1,4,{"p":("e",)})]] * 2
    for mode in ("dense_packed", "sparse_packed", "approx"):
        assert BudgetIndex(fronts, 2, 2, mode).query(0, 0) == (0,{})
