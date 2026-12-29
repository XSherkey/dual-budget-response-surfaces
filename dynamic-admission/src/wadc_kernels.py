"""Witness-anchored differential kernels with sparse representative storage."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numba import njit, prange
import static_reference as st

INF = np.int32(2_147_483_647)


@njit(inline="always")
def _put(dest, q, c, v, i, j):
    if st.prefer(c, v, i, j, dest[q, 0], dest[q, 1], dest[q, 2], dest[q, 3]):
        dest[q, 0], dest[q, 1], dest[q, 2], dest[q, 3] = c, v, i, j


@njit(inline="always")
def _offer2(primary, backup, q, c, v, i, j):
    """Insert one candidate into left-distinct top-2 cells."""
    pc, pv, pi, pj = primary[q, 0], primary[q, 1], primary[q, 2], primary[q, 3]
    bc, bv, bi, bj = backup[q, 0], backup[q, 1], backup[q, 2], backup[q, 3]
    if pc == INF:
        primary[q, 0], primary[q, 1], primary[q, 2], primary[q, 3] = c, v, i, j
        return
    if pi == i:
        if st.prefer(c, v, i, j, pc, pv, pi, pj):
            primary[q, 0], primary[q, 1], primary[q, 2], primary[q, 3] = c, v, i, j
        return
    if bc != INF and bi == i:
        if st.prefer(c, v, i, j, bc, bv, bi, bj):
            backup[q, 0], backup[q, 1], backup[q, 2], backup[q, 3] = c, v, i, j
        if st.prefer(backup[q, 0], backup[q, 1], backup[q, 2], backup[q, 3],
                     primary[q, 0], primary[q, 1], primary[q, 2], primary[q, 3]):
            old = primary[q].copy()
            primary[q] = backup[q]
            backup[q] = old
        return
    if st.prefer(c, v, i, j, pc, pv, pi, pj):
        primary[q, 0], primary[q, 1], primary[q, 2], primary[q, 3] = c, v, i, j
        if pi != i:
            backup[q, 0], backup[q, 1], backup[q, 2], backup[q, 3] = pc, pv, pi, pj
        return
    if bc == INF or st.prefer(c, v, i, j, bc, bv, bi, bj):
        backup[q, 0], backup[q, 1], backup[q, 2], backup[q, 3] = c, v, i, j


@njit(nogil=True, parallel=True, cache=True)
def full_rows_top2(left, right, ls, rs, bm, bucket_of, edges, nk):
    """Exact full row build returning primary and left-distinct backup."""
    bins = len(edges)
    primary = np.full((nk + 1, bins, 4), INF, np.int32)
    backup = np.full((nk + 1, bins, 4), INF, np.int32)
    work = np.zeros(nk + 1, np.int64)
    for k in prange(nk + 1):
        lo = max(0, k - (len(rs) - 2))
        hi = min(k, len(ls) - 2)
        for kl in range(lo, hi + 1):
            kr = k - kl
            i0, i1 = ls[kl], ls[kl + 1]
            j0, j1 = rs[kr], rs[kr + 1]
            for i in range(i0, i1):
                lc, lv = left[i, 1], left[i, 2]
                for j in range(j0, j1):
                    c = lc + right[j, 1]
                    if c > bm:
                        continue
                    v = lv + right[j, 2]
                    q = bucket_of[v]
                    _offer2(primary[k], backup[k], q, c, v, i, j)
                    work[k] += 1
    return primary, backup, work


@njit(nogil=True, cache=True)
def row_pruned(k, changed, sibling, co, so, bm, bucket_of, edges, primary, backup,
               axis, ids, target, restrict, v_min, v_max, top2, ce, se):
    """Prune whole unit-slope run pairs before enumerating their buckets."""
    work = 0
    for kc in range(max(0,k-len(so)+2), min(k,len(co)-2)+1):
        ks = k-kc
        i, iz = co[kc], co[kc+1]
        j0, jz = so[ks], so[ks+1]
        if i==iz or j0==jz:
            continue
        if restrict and (changed[iz-1,2]+sibling[jz-1,2]<v_min or
                         changed[i,2]+sibling[j0,2]>v_max):
            continue
        while i<iz:
            ie = ce[i]
            j = j0
            while j<jz:
                je = se[j]
                cost = changed[i,1]+sibling[j,1]
                if cost>bm:
                    break
                v0 = changed[i,2]+sibling[j,2]
                extent = min(bm-cost,ie-i+je-j-2)
                if restrict and v0>v_max:
                    break
                if not restrict or v0+extent>=v_min:
                    work+=1
                    for q in range(bucket_of[v0],bucket_of[v0+extent]+1):
                        if restrict and not target[q]:
                            continue
                        jump = max(0,(edges[q-1] if q else 0)-v0)
                        # At each sum the smallest feasible left index wins.
                        il = i if axis==0 else j
                        ir = j if axis==0 else i
                        el = ie if axis==0 else je
                        er = je if axis==0 else ie
                        dl = max(0,jump-(er-ir-1))
                        dr = jump-dl
                        li = ids[il+dl] if axis==0 else il+dl
                        ri = ir+dr if axis==0 else ids[ir+dr]
                        if top2:
                            _offer2(primary,backup,q,cost+jump,v0+jump,li,ri)
                            # A second distinct left either ties or first appears one step later.
                            if il+dl+1<el:
                                step=max(jump,dl+1)
                                if step<=extent and bucket_of[v0+step]==q:
                                    li2=ids[il+dl+1] if axis==0 else il+dl+1
                                    r2=ir+step-dl-1
                                    _offer2(primary,backup,q,cost+step,v0+step,li2,r2 if axis==0 else ids[r2])
                        else:
                            _put(primary,q,cost+jump,v0+jump,li,ri)
                j=je
            i=ie
    return work


@njit(nogil=True, parallel=True, cache=True)
def _diff_rows_kernel(
    row_ptr, buckets, costs, values, left_idx, right_idx,
    backup_costs, backup_values, backup_left, backup_right,
    old_to_new, keep_ids, added_ids, keep, added, changed, sibling,
    keep_offsets, added_offsets, changed_offsets, sibling_offsets,
    bm, bucket_of, edges, axis, tau_rebuild, tau_add, nk_new, maintain_top2, replenish,
):
    ce,se,ke,ae=st.run_end(changed),st.run_end(sibling),st.run_end(keep),st.run_end(added)
    ids=np.arange(len(changed),dtype=np.int32)
    n_old_rows = len(row_ptr) - 1
    bins = len(edges)
    out = np.full((nk_new + 1, bins, 4), INF, np.int32)
    out_backup = np.full((nk_new + 1, bins if maintain_top2 else 0, 4), INF, np.int32)
    stats = np.zeros((nk_new + 1, 6), np.int64)
    add_ratio = len(added) / max(1, len(changed))
    for k in prange(nk_new + 1):
        dest = out[k]
        bdest = out_backup[k]
        all_mask = np.ones(bins, np.bool_)
        inv = np.zeros(bins, np.bool_)
        backup_inv = np.zeros(bins, np.bool_)
        active = 0
        invalid = 0
        if k < n_old_rows:
            for z in range(row_ptr[k], row_ptr[k + 1]):
                q = int(buckets[z])
                if q>=bins:
                    continue
                active += 1
                old_changed = int(left_idx[z] if axis == 0 else right_idx[z])
                mapped = old_to_new[old_changed] if old_changed < len(old_to_new) else -1
                mapped_b = -1
                has_backup = maintain_top2 and z < len(backup_costs) and backup_costs[z] != INF
                if has_backup:
                    old_changed_b = int(backup_left[z] if axis == 0 else backup_right[z])
                    mapped_b = old_to_new[old_changed_b] if old_changed_b < len(old_to_new) else -1
                if mapped >= 0:
                    if axis == 0:
                        li, ri = mapped, int(right_idx[z])
                    else:
                        li, ri = int(left_idx[z]), mapped
                    if maintain_top2:
                        _offer2(dest, bdest, q, int(costs[z]), int(values[z]), li, ri)
                    else:
                        _put(dest, q, int(costs[z]), int(values[z]), li, ri)
                else:
                    if maintain_top2:
                        backup_inv[q] = True
                    elif not inv[q]:
                        inv[q] = True
                        invalid += 1
                if has_backup:
                    if mapped_b >= 0:
                        if axis == 0:
                            li, ri = mapped_b, int(backup_right[z])
                        else:
                            li, ri = int(backup_left[z]), mapped_b
                        _offer2(dest, bdest, q,
                                int(backup_costs[z]), int(backup_values[z]), li, ri)
                    else:
                        backup_inv[q] = True
                if maintain_top2 and mapped < 0:
                    backup_inv[q] = axis==1 or has_backup
                    # If a cell had no second distinct-left candidate, deleting
                    # its sole primary proves there is no surviving old pair.
                    # If a stored backup also existed and was deleted, scan to
                    # recover the exact surviving primary.
                    if axis==1 or (has_backup and mapped_b < 0):
                        if not inv[q]:
                            invalid += 1
                        inv[q] = True
                if maintain_top2 and backup_inv[q] and axis==0 and len(replenish):
                    # With one deleted left ID, only rank 3 can fill the vacancy.
                    i3,j3 = replenish[z,0],replenish[z,1]
                    if i3>=0:
                        li3=old_to_new[i3]
                        if li3>=0:
                            _offer2(dest,bdest,q,changed[li3,1]+sibling[j3,1],
                                    changed[li3,2]+sibling[j3,2],li3,j3)
                    backup_inv[q]=False
        alpha = invalid / max(1, active)
        full = alpha > tau_rebuild or add_ratio > tau_add
        work = 0
        if full:
            work += row_pruned(
                k, changed, sibling, changed_offsets, sibling_offsets, bm, bucket_of, edges,
                dest, bdest if maintain_top2 else out_backup[k], axis, ids,
                all_mask, False, 0, 0, maintain_top2, ce,se,
            )
        else:
            scan_mask = inv | backup_inv
            if invalid > 0 or (maintain_top2 and np.any(backup_inv)):
                # The invalid bucket interval is contiguous in the geometric
                # bucket order.  This is a safe value-domain pruning bound.
                qlo = bins - 1
                qhi = 0
                for q in range(bins):
                    if scan_mask[q]:
                        qlo = min(qlo, q)
                        qhi = max(qhi, q)
                v_min = 0 if qlo == 0 else int(edges[qlo - 1])
                v_max = int(edges[qhi]) - 1 if qhi + 1 < len(edges) else 2_147_483_647
                work += row_pruned(
                    k, keep, sibling, keep_offsets, sibling_offsets, bm, bucket_of, edges,
                    dest, bdest if maintain_top2 else out_backup[k], axis, keep_ids, scan_mask,
                    True, v_min, v_max, maintain_top2,ke,se,
                )
            if len(added) > 0:
                work += row_pruned(
                    k, added, sibling, added_offsets, sibling_offsets, bm, bucket_of, edges,
                    dest, bdest if maintain_top2 else out_backup[k], axis, added_ids, all_mask,
                    False, 0, 0, maintain_top2,ae,se,
                )
        stats[k, 0] = work
        stats[k, 1] = invalid
        stats[k, 2] = active
        stats[k, 3] = int(full)
        stats[k, 4] = int((not full) and invalid > 0)
        stats[k, 5] = int((not full) and maintain_top2 and np.any(backup_inv))
    return out, out_backup, stats


def diff_rows(
    row_ptr, buckets, costs, values, left_idx, right_idx,
    backup_costs, backup_values, backup_left, backup_right,
    old_to_new, keep_ids, added_ids, keep, added, changed, sibling,
    keep_offsets, added_offsets, changed_offsets, sibling_offsets,
    bm, bucket_of, edges, axis, tau_rebuild, tau_add, nk_new,
    maintain_top2=False, replenish=None,
):
    if replenish is None:
        replenish=np.empty((0,2),np.int32)
    return _diff_rows_kernel(
        row_ptr, buckets, costs, values, left_idx, right_idx,
        backup_costs, backup_values, backup_left, backup_right,
        old_to_new, keep_ids, added_ids, keep, added, changed, sibling,
        keep_offsets, added_offsets, changed_offsets, sibling_offsets,
        bm, bucket_of, edges, axis, tau_rebuild, tau_add, int(nk_new), int(maintain_top2),replenish,
    )


@dataclass
class SparseReps:
    row_ptr: np.ndarray
    buckets: np.ndarray
    costs: np.ndarray
    values: np.ndarray
    left_idx: np.ndarray
    right_idx: np.ndarray
    backup_costs: np.ndarray
    backup_values: np.ndarray
    backup_left: np.ndarray
    backup_right: np.ndarray
    reserve: np.ndarray | None = None

    @classmethod
    def from_dense(cls, dense, backup=None, left_size=0, right_size=0):
        active = np.argwhere(dense[:, :, 0] < INF)
        nrows = dense.shape[0]
        counts = np.bincount(active[:, 0], minlength=nrows) if len(active) else np.zeros(nrows, dtype=np.int64)
        row_ptr = np.r_[0, np.cumsum(counts)].astype(np.int32)
        pairs = dense[active[:, 0], active[:, 1]] if len(active) else np.empty((0, 4), np.int32)
        b_dtype = np.uint16 if dense.shape[1] < 65536 else np.uint32
        l_dtype = np.uint16 if left_size < 65536 else np.uint32
        r_dtype = np.uint16 if right_size < 65536 else np.uint32
        bk = np.empty(0, np.int32)
        bv = np.empty(0, np.int32)
        bl = np.empty(0, l_dtype)
        br = np.empty(0, r_dtype)
        if backup is not None:
            bk = np.full(len(active), INF, np.int32)
            bv = np.zeros(len(active), np.int32)
            bl = np.zeros(len(active), l_dtype)
            br = np.zeros(len(active), r_dtype)
            if len(active):
                got = backup[active[:, 0], active[:, 1]]
                valid = got[:, 0] < INF
                bk[valid] = got[valid, 0]
                bv[valid] = got[valid, 1]
                bl[valid] = got[valid, 2]
                br[valid] = got[valid, 3]
        return cls(
            row_ptr,
            active[:, 1].astype(b_dtype) if len(active) else np.empty(0, b_dtype),
            pairs[:, 0].astype(np.int32),
            pairs[:, 1].astype(np.int32),
            pairs[:, 2].astype(l_dtype),
            pairs[:, 3].astype(r_dtype),
            bk, bv, bl, br,
        )

    @property
    def n_active(self):
        return len(self.buckets)

    @property
    def logical_bytes(self):
        return self.primary_bytes + self.backup_bytes

    @property
    def primary_bytes(self):
        return int(sum(a.nbytes for a in (
            self.row_ptr, self.buckets, self.costs, self.values, self.left_idx, self.right_idx
        )))

    @property
    def backup_bytes(self):
        return int(sum(a.nbytes for a in (
            self.backup_costs, self.backup_values, self.backup_left, self.backup_right
        ))) + (0 if self.reserve is None else self.reserve.nbytes)

    @property
    def c(self):
        return 2 if len(self.backup_costs) else 1

    def kernel_args(self):
        return (
            self.row_ptr, self.buckets, self.costs, self.values,
            self.left_idx, self.right_idx, self.backup_costs, self.backup_values,
            self.backup_left, self.backup_right,
        )

    def materialize(self, n_bins):
        out = np.full((len(self.row_ptr) - 1, n_bins, 4), INF, np.int32)
        for k in range(len(self.row_ptr) - 1):
            for z in range(int(self.row_ptr[k]), int(self.row_ptr[k + 1])):
                out[k, int(self.buckets[z]), :] = (
                    self.costs[z], self.values[z], self.left_idx[z], self.right_idx[z]
                )
        return out

    def materialize_backup(self, n_bins):
        out = np.full((len(self.row_ptr) - 1, n_bins, 4), INF, np.int32)
        if not len(self.backup_costs):
            return out
        for k in range(len(self.row_ptr) - 1):
            for z in range(int(self.row_ptr[k]), int(self.row_ptr[k + 1])):
                out[k, int(self.buckets[z]), :] = (
                    self.backup_costs[z], self.backup_values[z],
                    self.backup_left[z], self.backup_right[z]
                )
        return out


def sparse_equal(a, b, include_indices=True):
    if a.n_active != b.n_active or a.c != b.c:
        return False
    fields = (a.row_ptr, a.buckets, a.costs, a.values)
    other = (b.row_ptr, b.buckets, b.costs, b.values)
    if include_indices:
        fields += (a.left_idx, a.right_idx)
        other += (b.left_idx, b.right_idx)
    fields += (a.backup_costs, a.backup_values)
    other += (b.backup_costs, b.backup_values)
    if include_indices:
        fields += (a.backup_left, a.backup_right)
        other += (b.backup_left, b.backup_right)
    return all(np.array_equal(x, y) for x, y in zip(fields, other))

# Exact replenishment costs extra space. Store the winner of each distinct
# left ID, ordered by cell and rank, *only* for the c=2 ablation. The ranks
# below the second cannot be inferred from two tuples after a deletion.
@njit(cache=True)
def third_ranks(entries,n):
    out=np.full((n,2),-1,np.int32)
    row=-1
    count=0
    for z in range(len(entries)):
        if z==0 or entries[z,0]!=entries[z-1,0] or entries[z,1]!=entries[z-1,1]:
            row+=1
            count=0
        count+=1
        if count==3:
            out[row,0],out[row,1]=entries[z,2],entries[z,3]
    assert row+1==n
    return out

@njit(cache=True)
def _reserve_delta(left,right,rs,edges,buckets,K,B,old,mapping,added,axis):
    entries=[(np.int32(-1),np.int32(-1),np.int32(-1),np.int32(-1))]
    for k,q,i,j in old:
        if axis==0:
            i=mapping[i]
            if i<0:
                continue
        else:
            j=mapping[j]
            if j<0:
                # Locate the first remaining item for this left ID by value.
                kr=k-left[i,0]
                if kr+1>=len(rs) or q>=len(edges):
                    continue
                low,high=rs[kr],rs[kr+1]
                target=(edges[q-1] if q else 0)-left[i,2]
                while low<high:
                    mid=(low+high)//2
                    if right[mid,2]<target:
                        low=mid+1
                    else:
                        high=mid
                if low==rs[kr+1] or left[i,1]+right[low,1]>B or buckets[left[i,2]+right[low,2]]!=q:
                    continue
                j=low
        entries.append((np.int32(k),np.int32(q),np.int32(i),np.int32(j)))
    for z in added:
        for y in range(len(right) if axis==0 else len(left)):
            i,j=(z,y) if axis==0 else (y,z)
            k=left[i,0]+right[j,0]
            if k>K:
                break
            if left[i,1]+right[j,1]<=B:
                q=buckets[left[i,2]+right[j,2]]
                entries.append((np.int32(k),np.int32(q),np.int32(i),np.int32(j)))
    out=np.empty((len(entries)-1,4),np.int32)
    for z in range(len(out)):
        for t in range(4):
            out[z,t]=entries[z+1][t]
    return out


def reserve_update(left,right,edges,buckets,K,B,old=None,alignment=None,axis=0):
    if old is None:
        old=np.empty((0,4),np.int32)
        mapping=np.empty(0,np.int32)
        added=np.arange(len(left),dtype=np.int32)
    else:
        mapping,added=alignment[:2]
    entries=_reserve_delta(left,right,st.offsets(right,int(right[-1,0])),edges,buckets,
                           K,B,old,mapping,added,axis)
    if not len(entries):
        return entries
    k,q,i,j=entries.T
    # Right rows have strictly increasing cost.
    a=entries[np.lexsort((j,i,q,k))]
    a=a[np.r_[True,np.any(a[1:,:3]!=a[:-1,:3],axis=1)]]
    k,q,i,j=a.T
    c=left[i,1]+right[j,1]
    v=left[i,2]+right[j,2]
    return a[np.lexsort((j,i,-v,c,q,k))]
