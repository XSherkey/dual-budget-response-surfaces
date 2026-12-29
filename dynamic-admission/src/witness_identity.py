"""Collision-safe frontier identity and alignment helpers."""
from __future__ import annotations

import hashlib
import json
import struct
from typing import Any, Iterable

import numpy as np


_FORCE_HASH_OVERRIDE: int | None = None


def set_force_hash_override(value: int | None) -> None:
    """Set a test-only digest override. ``None`` restores normal hashing."""
    global _FORCE_HASH_OVERRIDE
    _FORCE_HASH_OVERRIDE = None if value is None else int(value) & ((1 << 64) - 1)


def clear_force_hash_override() -> None:
    set_force_hash_override(None)


def canonical_witness(witness: Any) -> str:
    """Return a deterministic, JSON-safe canonical witness representation."""
    def pack(x):
        if isinstance(x, np.integer):
            x = int(x)
        if isinstance(x, dict):
            return ["dict", sorted((pack(k), pack(v)) for k,v in x.items())]
        if isinstance(x, (list,tuple)):
            return [type(x).__name__, [pack(i) for i in x]]
        if x is None or isinstance(x,(int,str,bool,float)):
            return [type(x).__name__, x]
        raise TypeError(f"Unsupported identity component {type(x)}")
    return json.dumps(pack(witness),ensure_ascii=False,separators=(",",":"),allow_nan=False)


def canonical_identity(value: Any) -> str:
    if isinstance(value, str):
        return value
    return canonical_witness(value)


def _digest(payload: bytes, force_hash_override: int | None = None) -> np.uint64:
    override = _FORCE_HASH_OVERRIDE if force_hash_override is None else force_hash_override
    if override is not None:
        return np.uint64(int(override) & ((1 << 64) - 1))
    return np.uint64(int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little"))


def leaf_hash(k: int, b: int, v: int, witness: Any, force_hash_override: int | None = None) -> np.uint64:
    payload = b"leaf-v2" + struct.pack("<qqq", int(k), int(b), int(v))
    payload += canonical_witness(witness).encode("utf8")
    return _digest(payload, force_hash_override)


def internal_hash(
    k: int,
    b: int,
    v: int,
    left_hash: int,
    right_hash: int,
    force_hash_override: int | None = None,
) -> np.uint64:
    payload = b"node-v2" + struct.pack(
        "<qqqQQ", int(k), int(b), int(v), int(left_hash), int(right_hash)
    )
    return _digest(payload, force_hash_override)


def _exact_key(exact: Any, stable: Any, version: Any, digest: Any) -> Any:
    if isinstance(exact, np.ndarray):
        return tuple(exact.tolist())
    if exact is not None:
        return canonical_identity(exact)
    if stable is not None:
        return (int(stable), int(version) if version is not None else 0)
    raise ValueError("Exact identity metadata is required")


def align_frontiers(
    old_table: np.ndarray,
    old_hashes: np.ndarray,
    new_table: np.ndarray,
    new_hashes: np.ndarray,
    old_stable_ids: np.ndarray | None = None,
    new_stable_ids: np.ndarray | None = None,
    old_versions: np.ndarray | None = None,
    new_versions: np.ndarray | None = None,
    old_exact_ids: Iterable[Any] | None = None,
    new_exact_ids: Iterable[Any] | None = None,
    **kwargs: Any,
):
    """Align by exact tuple plus witness/child identity.

    Hash equality only filters candidates. A same-coordinate witness change is
    therefore reported as delete plus add, including under forced collisions.
    """
    if old_exact_ids is None:
        old_exact_ids = kwargs.pop("old_exact", None)
    if new_exact_ids is None:
        new_exact_ids = kwargs.pop("new_exact", None)
    if old_stable_ids is None:
        old_stable_ids = kwargs.pop("old_ids", None)
    if new_stable_ids is None:
        new_stable_ids = kwargs.pop("new_ids", None)
    if kwargs:
        raise TypeError(f"unexpected alignment arguments: {sorted(kwargs)}")

    old = np.asarray(old_table, dtype=np.int32)
    new = np.asarray(new_table, dtype=np.int32)
    oh = np.asarray(old_hashes, dtype=np.uint64)
    nh = np.asarray(new_hashes, dtype=np.uint64)
    if old.ndim != 2 or new.ndim != 2 or old.shape[1] != 3 or new.shape[1] != 3:
        raise ValueError("frontier tables must have shape (n, 3)")
    if len(oh) != len(old) or len(nh) != len(new):
        raise ValueError("one witness hash is required per frontier row")

    def as_list(x, n, default):
        if x is None:
            return [default] * n
        out = list(x)
        if len(out) != n:
            raise ValueError("identity metadata length mismatch")
        return out

    if (isinstance(old_exact_ids, np.ndarray) and old_exact_ids.ndim==2
            and isinstance(new_exact_ids, np.ndarray) and new_exact_ids.ndim==2
            and old_exact_ids.dtype==new_exact_ids.dtype==np.int64):
        # Internal arrays are sorted Pareto frontiers with distinct (k,b).
        mapping = internal_map(old, new, oh, nh, old_exact_ids, new_exact_ids)
        keep = np.zeros(len(new), np.bool_)
        keep[mapping[mapping>=0]] = True
        return mapping, np.flatnonzero(~keep).astype(np.int32), keep, bool(len(old)==len(new) and keep.all())
    oe = as_list(old_exact_ids, len(old), None)
    ne = as_list(new_exact_ids, len(new), None)
    os = as_list(old_stable_ids, len(old), None)
    ns = as_list(new_stable_ids, len(new), None)
    ov = as_list(old_versions, len(old), 0)
    nv = as_list(new_versions, len(new), 0)

    old_by_coord: dict[tuple[int, int, int], list[int]] = {}
    new_by_coord: dict[tuple[int, int, int], list[int]] = {}
    for i, row in enumerate(old.tolist()):
        old_by_coord.setdefault(tuple(map(int, row)), []).append(i)
    for j, row in enumerate(new.tolist()):
        new_by_coord.setdefault(tuple(map(int, row)), []).append(j)

    old_to_new = np.full(len(old), -1, dtype=np.int32)
    keep = np.zeros(len(new), dtype=np.bool_)
    added: list[int] = []
    for coord, old_indices in old_by_coord.items():
        new_indices = new_by_coord.get(coord, [])
        used: set[int] = set()
        for oi in old_indices:
            ok = _exact_key(oe[oi], os[oi], ov[oi], oh[oi])
            match = None
            for nj in new_indices:
                if nj in used or int(oh[oi]) != int(nh[nj]):
                    continue
                nk = _exact_key(ne[nj], ns[nj], nv[nj], nh[nj])
                if ok == nk:
                    match = nj
                    break
            if match is not None:
                old_to_new[oi] = match
                keep[match] = True
                used.add(match)
        for nj in new_indices:
            if nj not in used:
                added.append(nj)
    for coord, new_indices in new_by_coord.items():
        if coord not in old_by_coord:
            added.extend(new_indices)

    added = sorted(set(added), key=lambda j: (int(new[j, 0]), int(new[j, 1]), -int(new[j, 2]), int(j)))
    exact_unchanged = (
        len(old) == len(new)
        and len(added) == 0
        and np.all(old_to_new == np.arange(len(old), dtype=np.int32))
    )
    return old_to_new, np.asarray(added, dtype=np.int32), keep, bool(exact_unchanged)

from numba import njit

@njit(cache=True)
def internal_map(old, new, oh, nh, oe, ne):
    out = np.full(len(old), -1, np.int32)
    j = 0
    for i in range(len(old)):
        while j < len(new) and (new[j,0],new[j,1]) < (old[i,0],old[i,1]):
            j += 1
        if (j<len(new) and oh[i]==nh[j] and old[i,0]==new[j,0] and old[i,1]==new[j,1]
            and old[i,2]==new[j,2] and oe[i,0]==ne[j,0] and oe[i,1]==ne[j,1]):
            out[i]=j
    return out


def parent_hashes(table, left, right):
    if _FORCE_HASH_OVERRIDE is not None:
        return np.full(len(table), _FORCE_HASH_OVERRIDE, np.uint64)
    return _batch_hash(table,left,right)


# Fixed 47-byte "node-v2" + <qqqQQ records, checked against hashlib in tests.
from numba import prange
_IV = np.array([0x6a09e667f3bcc908,0xbb67ae8584caa73b,0x3c6ef372fe94f82b,0xa54ff53a5f1d36f1,
                0x510e527fade682d1,0x9b05688c2b3e6c1f,0x1f83d9abfb41bd6b,0x5be0cd19137e2179],np.uint64)
_SIGMA = np.array([
 [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],
 [14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3],
 [11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4],
 [7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8],
 [9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13],
 [2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9],
 [12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11],
 [13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10],
 [6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5],
 [10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0]],np.int32)
_PREFIX=np.uint64(int.from_bytes(b"node-v2","little"))

@njit(inline="always")
def _rotate(x,n):
    return (x>>n)|(x<<(64-n))

@njit(inline="always")
def _mix(v,a,b,c,d,x,y):
    v[a]+=v[b]+x
    v[d]=_rotate(v[d]^v[a],32)
    v[c]+=v[d]
    v[b]=_rotate(v[b]^v[c],24)
    v[a]+=v[b]+y
    v[d]=_rotate(v[d]^v[a],16)
    v[c]+=v[d]
    v[b]=_rotate(v[b]^v[c],63)

def _hash_rows(table,left,right):
    result=np.empty(len(table),np.uint64)
    for i in prange(len(table)):
        v=np.empty(16,np.uint64)
        m=np.zeros(16,np.uint64)
        prev=_PREFIX
        for j in range(5):
            x=np.uint64(table[i,j]) if j<3 else (left[i] if j==3 else right[i])
            m[j]=prev|(x<<56)
            prev=x>>8
        m[5]=prev
        for j in range(8):
            v[j]=v[j+8]=_IV[j]
        v[0]^=np.uint64(0x01010008)
        initial=v[0]
        v[12]^=np.uint64(47)
        v[14]=~v[14]
        for r in range(12):
            s=_SIGMA[r%10]
            for j in range(4):
                _mix(v,j,4+j,8+j,12+j,m[s[2*j]],m[s[2*j+1]])
            for j in range(4):
                _mix(v,j,4+(j+1)%4,8+(j+2)%4,12+(j+3)%4,m[s[8+2*j]],m[s[9+2*j]])
        result[i]=initial^v[0]^v[8]
    return result

_hash_serial=njit(cache=True)(_hash_rows)
_hash_parallel=njit(cache=True,parallel=True)(_hash_rows)

def _batch_hash(table,left,right):
    return (_hash_parallel if len(table)>=1024 else _hash_serial)(table,left,right)
