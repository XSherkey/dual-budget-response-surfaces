"""V4.1 post-dominance coordinate alignment and c=1 matched row scheduler."""
import numpy as np
from numba import njit, prange
import static_reference as st
from wadc_kernels import INF, row_pruned


@njit(cache=True)
def check_coords(table):
    if table.ndim != 2 or table.shape[1] != 3:
        raise ValueError("expected a post-dominance (n,3) frontier")
    for i in range(1, len(table)):
        if (table[i-1,0], table[i-1,1], -table[i-1,2]) >= (table[i,0], table[i,1], -table[i,2]):
            raise ValueError("frontier coordinates must be unique and sorted by (k,b,-v)")


@njit(cache=True)
def align_coords(old, new):
    check_coords(old)
    check_coords(new)
    mapping = np.full(len(old), -1, np.int32)
    keep = np.empty(len(new), np.int32)
    add = np.empty(len(new), np.int32)
    i = na = nk = 0
    for j in range(len(new)):
        key = (new[j,0], new[j,1], -new[j,2])
        while i < len(old) and (old[i,0], old[i,1], -old[i,2]) < key:
            i += 1
        if i < len(old) and (old[i,0], old[i,1], -old[i,2]) == key:
            mapping[i] = j
            keep[nk] = j
            nk += 1
            i += 1
        else:
            add[na] = j
            na += 1
    return mapping, add[:na].copy(), keep[:nk].copy(), nk == len(old) == len(new)


@njit(cache=True, nogil=True)
def _repair(k, dest, left, right, ls, rs, le, re, bm, bucket, edges, csr,
            axis, mapping, keep_ids, add_ids, keep, added, ko, ao, ke, ae, tau, tau_add):
    ptr, bins, costs, values, li, ri = csr
    mask = np.zeros(len(edges), np.bool_)
    qlo, qhi = len(edges), -1
    invalid = active = 0
    if k+1 < len(ptr):
        for z in range(ptr[k], ptr[k+1]):
            q = np.int64(bins[z])
            if q >= len(edges):
                continue
            active += 1
            i, j = np.int64(li[z]), np.int64(ri[z])
            if axis == 0:
                i = mapping[i]
            else:
                j = mapping[j]
            if i < 0 or j < 0:
                invalid += 1
                mask[q] = True
                qlo, qhi = min(qlo,q), max(qhi,q)
            else:
                dest[q,0], dest[q,1], dest[q,2], dest[q,3] = costs[z], values[z], i, j
    sibling, so, se = (right,rs,re) if axis == 0 else (left,ls,le)
    if invalid > tau * max(1,active) or len(added) > tau_add * max(1,len(added)+len(keep)):
        dest[:,0] = INF
        work = st.row(k,left,right,ls,rs,le,re,bm,bucket,edges,dest,True)
        return work, invalid, active, 1, 0
    work = 0
    # No backup buffer in c=1. The backup argument is never accessed.
    if invalid:
        low = edges[qlo-1] if qlo else 0
        high = edges[qhi]-1
        work += row_pruned(k,keep,sibling,ko,so,bm,bucket,edges,dest,dest,
                           axis,keep_ids,mask,True,low,high,False,ke,se)
    if len(added):
        work += row_pruned(k,added,sibling,ao,so,bm,bucket,edges,dest,dest,
                           axis,add_ids,mask,False,0,0,False,ae,se)
    return work, invalid, active, 0, int(invalid>0)


@njit(cache=True, nogil=True, parallel=True)
def scheduled_diff(left,right,ls,rs,le,re,bm,bucket,edges,nk,order,bounds,csr,
                   axis,mapping,keep_ids,add_ids,keep,added,ko,ao,ke,ae,tau,tau_add):
    # Same LPT groups, full-row routine, key and Phase-A sort as st.scheduled_parallel.
    dense = np.empty((nk+1,len(edges),4),np.int32)
    indices = np.empty((nk+1,len(edges)),np.int32)
    lengths = np.empty(nk+1,np.int32)
    counts = np.zeros((nk+1,5),np.int64)
    for group in prange(len(bounds)-1):
        for p in range(bounds[group],bounds[group+1]):
            k = order[p]
            dense[k,:,0] = INF
            stats = _repair(k,dense[k],left,right,ls,rs,le,re,bm,bucket,edges,csr,
                            axis,mapping,keep_ids,add_ids,keep,added,ko,ao,ke,ae,tau,tau_add)
            for j in range(5):
                counts[k,j] = stats[j]
            active = np.flatnonzero(dense[k,:,0] < INF)
            keys = dense[k,active,0].astype(np.int64)*len(edges)+len(edges)-active
            indices[k,:len(active)] = active[np.argsort(keys)]
            lengths[k] = len(active)
    return dense, indices, lengths, counts
