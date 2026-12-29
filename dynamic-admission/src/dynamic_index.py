"""Static and dynamic dual-budget indexes with witness-safe WADC."""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter_ns
import math

import numpy as np
from numba import set_num_threads
from copy import deepcopy

import static_reference as st
from universal_buckets import thresholds as make_thresholds, slice_edges, lookup
from witness_identity import align_frontiers, canonical_identity, canonical_witness, parent_hashes, internal_map, leaf_hash
from wadc_kernels import SparseReps, diff_rows, full_rows_top2, INF, reserve_update, third_ranks


def _ms(start):
    return (perf_counter_ns() - start) / 1_000_000.0


def _counts(table):
    if len(table) == 0:
        return 0, 0, 0
    return int(table[:, 0].max()), int(table[:, 1].max()), int(table[:, 2].max())


@dataclass
class Node:
    node_id: int
    children: tuple[int, int] | None
    table: np.ndarray
    hashes: np.ndarray
    stable_ids: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    versions: np.ndarray = field(default_factory=lambda: np.empty(0, np.int32))
    exact_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=object))
    left_index: np.ndarray = field(default_factory=lambda: np.empty(0, np.int32))
    right_index: np.ndarray = field(default_factory=lambda: np.empty(0, np.int32))
    leaf_witnesses: list | None = None
    component: int = -1
    reps: SparseReps | None = None
    max_k: int = 0
    max_b: int = 0
    upper: int = 0
    query_rows: dict = field(default_factory=dict)
    pair_work: int = 0
    phase_a_ms: float = 0.0
    phase_b_ms: float = 0.0


@dataclass
class UpdateStats:
    total_ms: float = 0.0
    local_ms: float = 0.0
    align_ms: float = 0.0
    phase_a_ms: float = 0.0
    phase_b_ms: float = 0.0
    affected_nodes: int = 0
    early_stops: int = 0
    diff_rows: int = 0
    full_fallback_rows: int = 0
    fallback_scan_rows: int = 0
    backup_maintenance_scan_rows: int = 0
    invalidated_frac: float = 0.0
    total_pair_work: int = 0
    logical_bytes: int = 0
    reps_persist_bytes: int = 0
    unilateral_L: int = 0
    unilateral_R: int = 0
    bilateral_two_step: int = 0
    bilateral_full_fallback: int = 0
    backup_refresh_ms: float = 0.0
    changed_nodes: int = 0
    active_cells: int = 0
    invalidated_cells: int = 0
    q_u_sum: int = 0
    q_u_max: int = 0
    q_u_denominator: int = 0
    thm2_applicable_nodes: int = 0
    promotions: int = 0
    demotions: int = 0
    node_deletions: list = field(default_factory=list)
    s_reps: int = 0
    s_backups: int = 0
    s_ids_hashes: int = 0
    s_transient: int = 0
    s_total_persistent: int = 0


class DynamicApproxIndex:
    MODES = {
        "full_rebuild_spine": "spine",
        "full_rebuild_balanced": "balanced",
        "dynamic_spine": "spine",
        "naive_dynamic_balanced": "balanced",
        "dynamic_wadc_balanced": "balanced",
        "dynamic_wadc_hotcold": "hotcold",
    }

    def __init__(self, fronts, K, B, ppm=50_000, threads=6,
                 mode="dynamic_wadc_balanced", backups=1, tau=.35,
                 tau_add=1.0, tau_bilateral=.40, persistence="top3",
                 persist_work=250_000, u_max=None, block=2,
                 hot_clusters=None, shared_height=None):
        if mode not in self.MODES:
            raise ValueError(f"unknown mode {mode}")
        if backups not in (1, 2):
            raise ValueError("backups must be 1 or 2")
        if not (0 <= tau <= 1 and 0 <= tau_add <= 1 and 0 <= tau_bilateral <= 2):
            raise ValueError("invalid fallback threshold")
        if not fronts:
            raise ValueError("at least one cluster is required")
        self.K, self.B, self.ppm = int(K), int(B), int(ppm)
        self.threads = max(1, int(threads))
        self.mode, self.topology = mode, self.MODES[mode]
        self.backups = int(backups)
        self.tau, self.tau_add, self.tau_bilateral = float(tau), float(tau_add), float(tau_bilateral)
        self.persistence, self.persist_work = persistence, int(persist_work)
        self.block, self.M = max(1, int(block)), len(fronts)
        self.front_specs = [list(f) for f in fronts]
        self.epoch = 0
        self._stable_counter = 1
        self._transient_bytes_peak = 0
        self._build_topology(hot_clusters)
        self.height = int(shared_height) if shared_height is not None else 1 + int(self.depth[self.root_id])
        if self.height < self.depth[self.root_id]+1:
            raise ValueError("shared_height must cover every path")
        set_num_threads(self.threads)
        max_sum = self._front_utility_sum(self.front_specs)
        self.u_max = int(max_sum if u_max is None else u_max)
        if max_sum > self.u_max:
            raise ValueError("u_max does not cover current frontiers")
        self.universal_edges = make_thresholds(self.u_max, self.ppm, self.height)
        self.nodes = [None] * len(self.children_by_id)
        t = perf_counter_ns()
        initial_all = self._is_wadc() and self.persistence == "heavy"
        for i, front in enumerate(self.front_specs):
            self.nodes[i] = self._make_leaf(i, front)
        for nid in range(self.M, len(self.nodes)):
            l, r = self.children_by_id[nid]
            self.nodes[nid] = self._full_join(
                nid, self.nodes[l], self.nodes[r],
                persist=(self._initial_persist_for(nid) or initial_all), old=None
            )
        self.build_ms = _ms(t)
        self._assign_persistence(initial=True)
        self._release_unselected_reps()
        self._prepare_queries(self.nodes[self.root_id])

    def _is_wadc(self):
        return self.mode in ("dynamic_wadc_balanced", "dynamic_wadc_hotcold")

    def _build_topology(self, hot_clusters):
        self.children_by_id, self.depth = [None] * self.M, {i: 0 for i in range(self.M)}
        next_id = self.M
        def join(a, b):
            nonlocal next_id
            i = next_id
            next_id += 1
            self.children_by_id.append((a, b))
            self.depth[i] = max(self.depth[a], self.depth[b]) + 1
            return i
        if self.topology == "balanced":
            layer = list(range(self.M))
            while len(layer) > 1:
                nxt = [join(layer[i], layer[i + 1]) for i in range(0, len(layer) - 1, 2)]
                if len(layer) % 2:
                    nxt.append(layer[-1])
                layer = nxt
            self.root_id = layer[0]
        elif self.topology == "spine":
            roots = []
            for start in range(0, self.M, self.block):
                chunk = list(range(start, min(self.M, start + self.block)))
                while len(chunk) > 1:
                    nxt = [join(chunk[i], chunk[i + 1]) for i in range(0, len(chunk) - 1, 2)]
                    if len(chunk) % 2:
                        nxt.append(chunk[-1])
                    chunk = nxt
                roots.append(chunk[0])
            root = roots[0]
            for other in roots[1:]:
                root = join(root, other)
            self.root_id = root
        else:
            hot = set(hot_clusters or range(max(1, math.ceil(.2 * self.M))))
            if not hot or min(hot) < 0 or max(hot) >= self.M or len(hot) == self.M:
                raise ValueError("hot_clusters must define a nonempty proper subset")
            self.hot_clusters = tuple(sorted(hot))
            cold = [i for i in range(self.M) if i not in hot]
            def balanced(ids):
                layer = list(ids)
                while len(layer) > 1:
                    nxt = [join(layer[j], layer[j + 1]) for j in range(0, len(layer) - 1, 2)]
                    if len(layer) % 2:
                        nxt.append(layer[-1])
                    layer = nxt
                return layer[0]
            self.cold_root, self.hot_root = balanced(cold), balanced(list(self.hot_clusters))
            self.root_id = join(self.cold_root, self.hot_root)
        if len(self.children_by_id) != next_id:
            raise AssertionError("tree node id allocation")

    def _initial_persist_for(self, nid):
        if not self._is_wadc():
            return False
        if self.persistence in ("all", "heavy"):
            return True
        if self.persistence == "none":
            return False
        if self.persistence == "root":
            return nid == self.root_id
        if self.persistence in ("top2", "top3"):
            limit = 2 if self.persistence == "top2" else 3
            return self.depth[self.root_id] - self.depth[nid] < limit
        if isinstance(self.persistence, (set, list, tuple)):
            return nid in set(map(int, self.persistence))
        raise ValueError("persistence must be all/top2/top3/root/none/heavy or node IDs")

    def _assign_persistence(self, initial=False):
        internals = set(range(self.M, len(self.children_by_id)))
        if not self._is_wadc():
            self.persist_ids = set()
        elif self.persistence == "all":
            self.persist_ids = internals
        elif self.persistence == "none":
            self.persist_ids = set()
        elif self.persistence == "root":
            self.persist_ids = {self.root_id} & internals
        elif self.persistence in ("top2", "top3"):
            limit = 2 if self.persistence == "top2" else 3
            self.persist_ids = {i for i in internals if self.depth[self.root_id] - self.depth[i] < limit}
        elif isinstance(self.persistence, (set, list, tuple)):
            self.persist_ids = set(map(int, self.persistence)) & internals
        elif self.persistence == "heavy":
            self.persist_ids = {
                i for i in internals
                if self.nodes[i] is not None and self.nodes[i].pair_work >= self.persist_work
            }
            if self.root_id in internals:
                self.persist_ids.add(self.root_id)
        else:
            raise ValueError("persistence must be all/top2/top3/root/none/heavy or node IDs")

    def _release_unselected_reps(self):
        if not self._is_wadc():
            return
        for i in range(self.M, len(self.nodes)):
            if i not in self.persist_ids and self.nodes[i] is not None:
                self.nodes[i].reps = None

    # ---------- identity and leaf construction ----------
    def _new_stable_id(self):
        out = self._stable_counter
        self._stable_counter += 1
        return out

    @staticmethod
    def _front_utility_sum(fronts):
        total = 0
        for f in fronts:
            vals = [int(x[2]) for x in f if len(x) >= 3]
            if vals:
                total += max(vals)
        return total

    def _ensure_u_max(self, total):
        total = int(total)
        if total <= self.u_max:
            return
        self.u_max = total
        if self.ppm == 0:
            self.universal_edges = np.arange(1, total + 2, dtype=np.int64)
            return
        edges = list(map(int, self.universal_edges.tolist()))
        denominator = 1_000_000 * self.height
        while edges[-1] <= total:
            lo = edges[-1]
            edges.append(lo + (lo * self.ppm + denominator - 1) // denominator)
        self.universal_edges = np.asarray(edges, dtype=np.int64)

    def _reuse_metadata(self, old, table, exact_ids):
        old_map = {}
        if old is not None:
            for i, row in enumerate(old.table.tolist()):
                coord = tuple(map(int, row))
                old_map[(coord, canonical_identity(old.exact_ids[i]))] = (int(old.stable_ids[i]), int(old.versions[i]))
        stable, versions = np.empty(len(table), np.int64), np.empty(len(table), np.int32)
        for i, row in enumerate(table.tolist()):
            coord = tuple(map(int, row))
            key = (coord, canonical_identity(exact_ids[i]))
            if key in old_map:
                stable[i], versions[i] = old_map[key]
            else:
                stable[i] = self._new_stable_id()
                versions[i] = self.epoch
        return stable, versions

    def _parent_metadata(self,left,right,table,links,old):
        li,ri = links.T
        exact = np.column_stack((left.stable_ids[li],right.stable_ids[ri]))
        hashes = parent_hashes(table,left.hashes[li],right.hashes[ri])
        versions = np.full(len(table), self.epoch, np.int32)
        stable = np.arange(self._stable_counter,self._stable_counter+len(table),dtype=np.int64)
        self._stable_counter += len(table)
        if old is not None:
            mapping = internal_map(old.table,table,old.hashes,hashes,old.exact_ids,exact)
            kept = mapping>=0
            stable[mapping[kept]] = old.stable_ids[kept]
            versions[mapping[kept]] = old.versions[kept]
        return hashes,exact,stable,versions

    def _make_leaf(self, nid, front, old=None):
        rows = []
        for item in front:
            if len(item) < 3:
                raise ValueError("front row needs k,b,v")
            witness = deepcopy(item[3]) if len(item) > 3 else {}
            k, b, v = map(int, item[:3])
            if min(k, b, v) < 0:
                raise ValueError("negative frontier coordinate")
            rows.append((k, b, v, witness))
        if not any((x[0], x[1], x[2]) == (0, 0, 0) for x in rows):
            rows.append((0, 0, 0, {}))
        rows.sort(key=lambda x: (x[0], x[1], -x[2], canonical_witness(x[3])))
        raw = np.asarray([x[:3] for x in rows], np.int32)
        hs = np.asarray([leaf_hash(*x[:3], x[3]) for x in rows], np.uint64)
        upper = int(raw[:, 2].max()) if len(raw) else 0
        self._ensure_u_max(upper)
        edge, bucket = slice_edges(self.universal_edges, upper), lookup(slice_edges(self.universal_edges, upper), upper)
        table, links = st.trim_leaf(raw, bucket, len(edge), int(raw[:, 1].max()) if len(raw) else 0)
        owner = links[:, 0].astype(np.int32)
        witnesses = [rows[int(i)][3] for i in owner]
        exact = np.asarray([canonical_witness(w) for w in witnesses], dtype=np.str_)
        hashes = hs[owner]
        stable, versions = self._reuse_metadata(old, table, exact)
        mk, mb, up = _counts(table)
        node = Node(nid, None, table, hashes, stable, versions, exact,
                    leaf_witnesses=witnesses, component=nid,
                    max_k=mk, max_b=mb, upper=up)
        return node

    # ---------- joins ----------
    def _context(self, left, right):
        upper = left.upper + right.upper
        self._ensure_u_max(upper)
        edge = slice_edges(self.universal_edges, upper)
        bucket = lookup(edge, upper)
        return upper, edge, bucket, min(self.K, left.max_k + right.max_k), min(self.B, left.max_b + right.max_b)

    def _full_join(self, nid, left, right, persist=False, old=None):
        _, edges, bucket, nk, bm = self._context(left, right)
        ls, rs = st.offsets(left.table, left.max_k), st.offsets(right.table, right.max_k)
        le, re = st.run_end(left.table), st.run_end(right.table)
        t = perf_counter_ns()
        backup = None
        indices=lengths=None
        if self.backups == 2 and persist:
            dense, backup, work = full_rows_top2(left.table, right.table, ls, rs, bm, bucket, edges, nk)
            total_work = int(work.sum())
        elif self.threads > 1 and len(left.table)*len(right.table)>=250_000:
            weights = st.estimate_rows(ls, rs, nk)
            order, bounds = st.assigned_rows(weights, self.threads, True)
            dense, indices, lengths, counts, _ = st.scheduled_parallel(
                left.table, right.table, ls, rs, le, re, bm, bucket, edges, nk,
                order, bounds, True, 0, True, False
            )
            total_work = int(counts.sum())
        else:
            dense, total = st.serial_a(left.table, right.table, ls, rs, le, re, bm, bucket, edges, nk, True)
            total_work = int(total)
        phase_a = _ms(t)
        self._transient_bytes_peak = max(self._transient_bytes_peak, int(dense.nbytes + (backup.nbytes if backup is not None else 0)))
        t = perf_counter_ns()
        table, links = st.phase_b(dense, bm, indices, lengths)
        phase_b = _ms(t)
        hashes, exact, stable, versions = self._parent_metadata(left,right,table,links,old)
        rep = SparseReps.from_dense(dense, backup if (persist and self.backups == 2) else None,
                                    len(left.table), len(right.table)) if persist else None
        mk, mb, up = _counts(table)
        if rep is not None and self.backups==2:
            rep.reserve = reserve_update(left.table,right.table,edges,bucket,nk,bm)
        node = Node(nid, (left.node_id, right.node_id), table, hashes, stable, versions, exact,
                    links[:, 0].astype(np.int32), links[:, 1].astype(np.int32), reps=rep,
                    max_k=mk, max_b=mb, upper=up, pair_work=total_work,
                    phase_a_ms=phase_a, phase_b_ms=phase_b)
        return node

    def _alignment(self, old, new):
        t = perf_counter_ns()
        result = align_frontiers(old.table, old.hashes, new.table, new.hashes,
                                 old.stable_ids, new.stable_ids, old.versions, new.versions,
                                 old.exact_ids, new.exact_ids)
        return result, _ms(t)

    def _diff_once(self, reps, old_child, new_child, sibling, axis, new_left, new_right, stats, alignment):
        mapping, add_ids, keep_mask, _ = alignment
        keep_ids, add_ids = np.flatnonzero(keep_mask).astype(np.int32), np.asarray(add_ids, np.int32)
        keep, added, changed, sibling_table = new_child.table[keep_ids], new_child.table[add_ids], new_child.table, sibling.table
        ko = st.offsets(keep, int(keep[:, 0].max()) if len(keep) else 0)
        ao = st.offsets(added, int(added[:, 0].max()) if len(added) else 0)
        co, so = st.offsets(changed, new_child.max_k), st.offsets(sibling_table, sibling.max_k)
        _, edges, bucket, nk, bm = self._context(new_left, new_right)
        t = perf_counter_ns()
        replenish = reserve = None
        if self.backups==2:
            if axis==0 and np.count_nonzero(mapping<0)==1:
                replenish=third_ranks(reps.reserve,reps.n_active)
            reserve=reserve_update(new_left.table,new_right.table,edges,bucket,nk,bm,
                                   reps.reserve,alignment,axis)
        dense, backup, rows = diff_rows(*reps.kernel_args(), mapping, keep_ids, add_ids, keep, added, changed,
                                         sibling_table, ko, ao, co, so, bm, bucket, edges, axis,
                                         self.tau, self.tau_add, nk_new=nk, maintain_top2=(self.backups == 2), replenish=replenish)
        stats.phase_a_ms += _ms(t)
        stats.total_pair_work += int(rows[:, 0].sum())
        stats.full_fallback_rows += int(rows[:, 3].sum())
        stats.fallback_scan_rows += int(rows[:, 4].sum())
        stats.backup_maintenance_scan_rows += int(rows[:, 5].sum())
        stats.diff_rows += int(np.sum(rows[:, 3] == 0))
        stats.invalidated_cells += int(rows[:, 1].sum())
        stats.active_cells += int(rows[:, 2].sum())
        q_u = int(np.sum(mapping < 0))
        self._transient_bytes_peak = max(self._transient_bytes_peak, int(dense.nbytes + backup.nbytes))
        return dense, backup, reserve

    def _make_parent_from_reps(self, nid, left, right, dense, backup, persist, old=None):
        bm = min(self.B, left.max_b + right.max_b)
        t = perf_counter_ns()
        table, links = st.phase_b(dense, bm)
        phase_b = _ms(t)
        hashes, exact, stable, versions = self._parent_metadata(left,right,table,links,old)
        rep = SparseReps.from_dense(dense, backup if self.backups == 2 else None,
                                    len(left.table), len(right.table)) if persist else None
        mk, mb, up = _counts(table)
        node = Node(nid, (left.node_id, right.node_id), table, hashes, stable, versions, exact,
                    links[:, 0].astype(np.int32), links[:, 1].astype(np.int32), reps=rep,
                    max_k=mk, max_b=mb, upper=up, phase_b_ms=phase_b)
        return node, phase_b

    # ---------- updates ----------
    def update(self, changed_fronts: dict[int, list], local_ms=0.0):
        start = perf_counter_ns()
        if not isinstance(changed_fronts, dict):
            raise TypeError("changed_fronts must map leaf IDs to frontiers")
        if any(int(i) < 0 or int(i) >= self.M for i in changed_fronts):
            raise IndexError("changed leaf outside tree")
        self.epoch += 1
        prospective = list(self.front_specs)
        for i, front in changed_fronts.items():
            prospective[int(i)] = list(front)
        self._ensure_u_max(self._front_utility_sum(prospective))
        stats = UpdateStats(local_ms=float(local_ms))
        old_nodes, new_nodes = self.nodes, self.nodes.copy()
        semantic = set()
        self._transient_bytes_peak = 0
        for i, front in changed_fronts.items():
            nid, t = int(i), perf_counter_ns()
            leaf = self._make_leaf(nid, front, old_nodes[nid])
            stats.local_ms += _ms(t)
            new_nodes[nid] = leaf
            if not self._same(old_nodes[nid], leaf):
                semantic.add(nid)

        for nid in range(self.M, len(self.children_by_id)):
            l, r = self.children_by_id[nid]
            call = bool(changed_fronts) if self.mode in ("full_rebuild_spine", "full_rebuild_balanced") else (l in semantic or r in semantic)
            if not call:
                continue
            old, left, right = old_nodes[nid], new_nodes[l], new_nodes[r]
            left_changed, right_changed = l in semantic, r in semantic
            stats.affected_nodes += 1
            use_wadc = self._is_wadc() and old.reps is not None
            if use_wadc:
                churn = 0.
                align = {}
                for axis,child in enumerate((l,r)):
                    if child not in semantic:
                        continue
                    alignment,elapsed = self._alignment(old_nodes[child],new_nodes[child])
                    align[axis] = alignment
                    stats.align_ms += elapsed
                    q = int(np.sum(alignment[0]<0))
                    N = len(old_nodes[child].table)
                    stats.node_deletions.append((nid,axis,q,N,q/max(1,N)))
                    stats.q_u_sum += q
                    stats.q_u_max = max(stats.q_u_max,q)
                    stats.q_u_denominator += N
                    churn += (q+len(alignment[1]))/max(1,len(new_nodes[child].table))
                    if axis==0 and not right_changed and q<self.backups:
                        stats.thm2_applicable_nodes += 1
            if use_wadc and left_changed and right_changed:
                if churn < self.tau_bilateral:
                    stats.bilateral_two_step += 1
                    mid, mid_b, mid_reserve = self._diff_once(old.reps, old_nodes[l], left, old_nodes[r], 0, left, old_nodes[r], stats,align[0])
                    mid_reps = SparseReps.from_dense(mid, mid_b if self.backups == 2 else None,
                                                     len(left.table), len(old_nodes[r].table))
                    mid_reps.reserve = mid_reserve
                    dense, backup, reserve = self._diff_once(mid_reps, old_nodes[r], right, left, 1, left, right, stats,align[1])
                    parent, pb = self._make_parent_from_reps(nid, left, right, dense, backup, True, old)
                    parent.reps.reserve = reserve
                    stats.phase_b_ms += pb
                    self._transient_bytes_peak = max(self._transient_bytes_peak,
                                                     int(mid.nbytes + mid_b.nbytes + mid_reps.logical_bytes + dense.nbytes + backup.nbytes))
                    del mid, mid_b, mid_reps, mid_reserve, dense, backup
                else:
                    stats.bilateral_full_fallback += 1
                    parent = self._full_join(nid, left, right, persist=True, old=old)
                    stats.phase_a_ms += parent.phase_a_ms
                    stats.phase_b_ms += parent.phase_b_ms
                    stats.total_pair_work += parent.pair_work
                    stats.full_fallback_rows += min(self.K,left.max_k + right.max_k) + 1
            elif use_wadc and (left_changed or right_changed):
                axis = 0 if left_changed else 1
                if axis == 0:
                    stats.unilateral_L += 1
                    dense, backup, reserve = self._diff_once(old.reps, old_nodes[l], left, right, 0, left, right, stats,align[0])
                else:
                    stats.unilateral_R += 1
                    dense, backup, reserve = self._diff_once(old.reps, old_nodes[r], right, left, 1, left, right, stats,align[1])
                parent, pb = self._make_parent_from_reps(nid, left, right, dense, backup, True, old)
                parent.reps.reserve = reserve
                stats.phase_b_ms += pb
                del dense, backup
            else:
                estimated = len(left.table) * len(right.table)
                promote = self.persistence == "heavy" and self._is_wadc() and nid not in self.persist_ids and estimated >= self.persist_work
                want_persist = nid in self.persist_ids or promote
                parent = self._full_join(nid, left, right, persist=want_persist, old=old)
                stats.phase_a_ms += parent.phase_a_ms
                stats.phase_b_ms += parent.phase_b_ms
                stats.total_pair_work += parent.pair_work
                stats.full_fallback_rows += min(self.K, left.max_k + right.max_k) + 1
                if promote:
                    self.persist_ids.add(nid)
                    stats.promotions += 1
            if self.persistence == "heavy" and self._is_wadc():
                estimated = len(left.table) * len(right.table)
                if nid in self.persist_ids and nid != self.root_id and estimated < 0.5 * self.persist_work:
                    parent.reps = None
                    self.persist_ids.discard(nid)
                    stats.demotions += 1
            if not self._same(old, parent):
                semantic.add(nid)
            else:
                stats.early_stops += 1
            new_nodes[nid] = parent
        self.nodes, self.front_specs = new_nodes, prospective
        self._prepare_queries(self.nodes[self.root_id])
        stats.changed_nodes = len(semantic)
        stats.invalidated_frac = stats.invalidated_cells / max(1, stats.active_cells)
        mem = self.memory_breakdown()
        stats.logical_bytes = mem["logical_bytes"]
        stats.reps_persist_bytes = mem["s_reps"] + mem["s_backups"]
        stats.s_reps, stats.s_backups = mem["s_reps"], mem["s_backups"]
        stats.s_ids_hashes, stats.s_transient = mem["s_ids_hashes"], max(mem["s_transient"], self._transient_bytes_peak)
        stats.s_total_persistent = mem["s_total_persistent"]
        stats.total_ms = _ms(start) + local_ms
        return stats

    @staticmethod
    def _same(a, b):
        return a is not None and b is not None and np.array_equal(a.table, b.table) and np.array_equal(a.exact_ids, b.exact_ids)

    # ---------- queries and accounting ----------
    def _prepare_queries(self, node):
        node.query_rows = np.r_[0,np.flatnonzero(np.diff(node.table[:,0]))+1,len(node.table)].astype(np.int32)

    def _query_index(self, node, k, b):
        if k < 0 or b < 0:
            return -1
        return st.find_label(node.table,node.query_rows,k,b)

    def query(self, K, B):
        node = self.nodes[self.root_id]
        ix = self._query_index(node, int(K), int(B))
        if ix < 0:
            return 0, {}
        assignment, stack = {}, [(self.root_id, ix)]
        while stack:
            nid, at = stack.pop()
            cur = self.nodes[nid]
            if cur.children is None:
                for task, route in cur.leaf_witnesses[at].items():
                    if task in assignment:
                        raise AssertionError(f"duplicate task in witness {task}")
                    assignment[task] = route
            else:
                l, r = cur.children
                stack.append((l, int(cur.left_index[at])))
                stack.append((r, int(cur.right_index[at])))
        return int(node.table[ix, 2]), assignment

    def query_all(self):
        return np.asarray([[self.query(k, b)[0] for b in range(self.B + 1)] for k in range(self.K + 1)], np.int32)

    def representative_cells(self, node_id=None, include_backup=False):
        node = self.nodes[self.root_id if node_id is None else int(node_id)]
        if node.reps is None:
            return {} if not include_backup else ({}, {})
        bins = int(node.reps.buckets.max()) + 1 if node.reps.n_active else 1
        primary = node.reps.materialize(bins)
        out = {(int(k), int(q)): (int(primary[k, q, 0]), int(primary[k, q, 1]))
               for k, q in np.argwhere(primary[:, :, 0] < INF)}
        if include_backup and node.reps.c == 2:
            second = node.reps.materialize_backup(bins)
            return out, {(int(k), int(q)): (int(second[k, q, 0]), int(second[k, q, 1]))
                         for k, q in np.argwhere(second[:, :, 0] < INF)}
        return out

    def memory_breakdown(self):
        reps = backups = ids = other = 0
        for n in self.nodes:
            other += n.table.nbytes + n.left_index.nbytes + n.right_index.nbytes
            ids += n.hashes.nbytes + n.stable_ids.nbytes + n.versions.nbytes + n.exact_ids.nbytes
            if n.reps is not None:
                reps += n.reps.primary_bytes
                backups += n.reps.backup_bytes
        other += self.nodes[self.root_id].query_rows.nbytes + self.universal_edges.nbytes
        total = reps + backups + ids + other
        return dict(s_reps=int(reps), s_backups=int(backups), s_ids_hashes=int(ids),
                    s_transient=int(self._transient_bytes_peak), s_total_persistent=int(total),
                    logical_bytes=int(total))

    def snapshot(self):
        return {"root_table": self.nodes[self.root_id].table.copy(), "root_hashes": self.nodes[self.root_id].hashes.copy(),
                "root_stable_ids": self.nodes[self.root_id].stable_ids.copy(),
                "tree_hash": tuple(tuple(int(x) for x in n.hashes) if n else () for n in self.nodes), **self.memory_breakdown()}

    def metrics(self):
        mem = self.memory_breakdown()
        return {"nodes": len(self.nodes), "leaves": self.M, "root_labels": len(self.nodes[self.root_id].table),
                "height": self.height, "logical_bytes": mem["logical_bytes"],
                "reps_persist_bytes": mem["s_reps"] + mem["s_backups"],
                "reps_percent": 100 * (mem["s_reps"] + mem["s_backups"]) / max(1, mem["logical_bytes"]), **mem}
