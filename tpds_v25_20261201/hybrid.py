"""Block tree reduction with certified geometric trimming."""
from time import perf_counter
import numpy as np
from numba import njit

from algorithms import Node, find_label, thresholds
from row_accumulator import offsets

PAIR_LIMIT = 900_000_000
ROW_LIMIT = 2_000_000


@njit(cache=True)
def prefix(tree, b):
    j = b + 1
    best = -1
    while j:
        best = max(best, tree[j])
        j -= j & -j
    return best


@njit(cache=True)
def bucket_join(left, right, kmax, bmax, edges, upper, limit, pruning):
    """Enumerate only first representatives of constant-bucket runs when pruning."""
    amax, zmax = left[-1, 0], right[-1, 0]
    astarts, zstarts = offsets(left, amax), offsets(right, zmax)
    table = np.zeros(upper + 1, np.int32)
    j = 0
    for v in range(upper + 1):
        while edges[j] <= v:
            j += 1
        table[v] = j
    cost = np.empty(len(edges), np.int32)
    value = np.empty_like(cost)
    back_l = np.empty_like(cost)
    back_r = np.empty_like(cost)
    history = np.full(bmax + 2, -1, np.int32)
    out = np.empty((512, 3), np.int32)
    back = np.empty((512, 2), np.int32)
    count = visited = skipped = jumped = 0
    for k in range(min(kmax, amax + zmax) + 1):
        value.fill(-1)
        for kl in range(max(0, k - zmax), min(amax, k) + 1):
            kr = k - kl
            ls, le = astarts[kl], astarts[kl + 1]
            rs, re = zstarts[kr], zstarts[kr + 1]
            if ls == le or rs == re:
                continue
            minimum = left[ls, 1] + right[rs, 1]
            vmax = left[le - 1, 2] + right[re - 1, 2]
            if minimum > bmax or (pruning and prefix(history, minimum) >= vmax):
                skipped += 1
                continue
            # Iterate over the shorter row, skipping contiguous runs in the other.
            swap = le - ls > re - rs
            a, z = (right, left) if swap else (left, right)
            begin, end = (rs, re) if swap else (ls, le)
            start, stop = (ls, le) if swap else (rs, re)
            for ia in range(begin, end):
                ba, va = a[ia, 1], a[ia, 2]
                if ba + z[start, 1] > bmax:
                    break
                iz = start
                while iz < stop:
                    bb = ba + z[iz, 1]
                    if bb > bmax:
                        break
                    v = va + z[iz, 2]
                    bucket = table[v]
                    if value[bucket] < 0 or bb < cost[bucket] or (bb == cost[bucket] and v > value[bucket]):
                        cost[bucket], value[bucket] = bb, v
                        back_l[bucket] = iz if swap else ia
                        back_r[bucket] = ia if swap else iz
                    visited += 1
                    if visited > limit:
                        return out[:0], back[:0], visited, skipped, jumped, 1
                    iz += 1
                    if pruning and iz < stop and table[va + z[iz, 2]] == bucket:
                        threshold = edges[bucket - 1] if bucket == 0 else edges[bucket]
                        low, high = iz, stop
                        while low < high:
                            mid = (low + high) // 2
                            if va + z[mid, 2] < threshold:
                                low = mid + 1
                            else:
                                high = mid
                        jumped += low - iz
                        iz = low
        active = np.flatnonzero(value >= 0)
        keys = cost[active].astype(np.int64) * (upper + 1) + upper - value[active]
        for bucket in active[np.argsort(keys)]:
            b, v = cost[bucket], value[bucket]
            if prefix(history, b) >= v:
                continue
            if count == len(out):
                big = np.empty((2 * count, 3), np.int32)
                ptr = np.empty((2 * count, 2), np.int32)
                big[:count], ptr[:count] = out, back
                out, back = big, ptr
            out[count, 0], out[count, 1], out[count, 2] = k, b, v
            back[count, 0], back[count, 1] = back_l[bucket], back_r[bucket]
            count += 1
            cur = b + 1
            while cur < len(history):
                history[cur] = max(history[cur], v)
                cur += cur & -cur
    return out[:count].copy(), back[:count].copy(), visited, skipped, jumped, 0


class HybridIndex:
    def __init__(self, fronts, k, b, ppm, block_size, pruning=True):
        self.fronts = fronts
        self.nodes = []
        self.visited = self.skipped = self.jumped = 0
        self.max_labels = 0
        self.deadline = perf_counter() + 12
        leaves = []
        groups = (len(fronts) + block_size - 1) // block_size
        self.height = (min(len(fronts), block_size) - 1).bit_length() + groups - 1
        for i, f in enumerate(fronts):
            data = np.asarray([r[:3] for r in f], np.int32)
            order = np.lexsort((data[:, 1], data[:, 0])).astype(np.int32)
            leaves.append(Node(data[order], None, leaf_order=order, component=i, max_k=int(data[:, 0].max()),
                               max_b=int(data[:, 1].max()), upper=int(data[:, 2].max())))
        self.leaf_bytes = sum(n.leaf_order.nbytes for n in leaves)
        def join(l, r):
            if perf_counter() > self.deadline:
                raise TimeoutError("hybrid construction deadline")
            mk, mb = min(k, l.max_k + r.max_k), min(b, l.max_b + r.max_b)
            if mb >= ROW_LIMIT:
                raise MemoryError("cost row guard")
            upper = l.upper + r.upper
            if upper > 2_000_000:
                raise MemoryError("value lookup guard")
            edges = thresholds(upper, ppm, self.height)
            table, ptr, n, skips, jumps, status = bucket_join(
                l.table, r.table, mk, mb, edges, upper, PAIR_LIMIT - self.visited, pruning)
            self.visited += n
            self.skipped += skips
            self.jumped += jumps
            if status:
                raise TimeoutError("hybrid representative visit guard")
            lp = ptr[:, 0].astype(np.uint16 if len(l.table) <= 65536 else np.uint32)
            rp = ptr[:, 1].astype(np.uint16 if len(r.table) <= 65536 else np.uint32)
            node = Node(table, (l, r), lp, rp, max_k=mk, max_b=mb, upper=upper)
            self.max_labels = max(self.max_labels, len(table))
            l.table = r.table = None
            self.nodes.append(node)
            return node
        root = None
        for offset in range(0, len(leaves), block_size):
            block = leaves[offset:offset + block_size]
            while len(block) > 1:
                block = [join(block[i], block[i + 1]) if i + 1 < len(block) else block[i]
                         for i in range(0, len(block), 2)]
            root = block[0] if root is None else join(root, block[0])
        self.root = root
        self.rows = np.r_[0, np.flatnonzero(np.diff(root.table[:, 0])) + 1, len(root.table)].astype(np.int32)
        self.array_bytes = root.table.nbytes + self.rows.nbytes + self.leaf_bytes + sum(
            n.left_index.nbytes + n.right_index.nbytes for n in self.nodes)

    def query(self, k, b):
        index = int(find_label(self.root.table, self.rows, k, b))
        value = int(self.root.table[index, 2])
        assignment = {}
        stack = [(self.root, index)]
        while stack:
            node, index = stack.pop()
            if node.children is None:
                assignment.update(self.fronts[node.component][node.leaf_order[index]][3])
            else:
                stack.append((node.children[0], node.left_index[index]))
                stack.append((node.children[1], node.right_index[index]))
        return value, assignment
