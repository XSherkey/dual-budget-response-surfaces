"""Serial snapshot updates with logical node indirection, plus matched V3 controls."""
from copy import deepcopy
from dataclasses import dataclass, field
from time import perf_counter_ns
import sys
import numpy as np

import static_reference as st
from dynamic_index import DynamicApproxIndex, Node, UpdateStats, _counts, _ms
from universal_buckets import slice_edges
from wadc_kernels import SparseReps
from vw_kernels import align_coords, check_coords, scheduled_diff


@dataclass(slots=True)
class ValueNode:
    node_id: int
    children: tuple[int,int] | None
    table: np.ndarray
    left_index: np.ndarray = field(default_factory=lambda: np.empty(0,np.int32))
    right_index: np.ndarray = field(default_factory=lambda: np.empty(0,np.int32))
    leaf_witnesses: list | None = None
    reps: SparseReps | None = None
    max_k: int = 0
    max_b: int = 0
    upper: int = 0
    query_rows: np.ndarray | None = None


@dataclass
class Stats(UpdateStats):
    changed_leaves: int = 0
    affected_value_nodes: int = 0
    leaf_ms: float = 0.
    meta_ms: float = 0.
    csr_ms: float = 0.
    full_rows: int = 0


MODES = {'FS':'full_rebuild_spine', 'FB':'full_rebuild_balanced',
         'NB-VW-NoStop':'naive_dynamic_balanced',
         'NB-Coupled':'naive_dynamic_balanced','NB-VW':'naive_dynamic_balanced',
         'WB-Coupled':'dynamic_wadc_balanced','WB-VW':'dynamic_wadc_balanced'}


class VWDecoupledIndex(DynamicApproxIndex):
    """Only coupled controls use the V3 identity helpers. No retained input fronts."""
    def __init__(self, fronts, K, B, *, mode='NB-VW', cache=False, **opts):
        if opts.get('backups',1)!=1 or opts.get('persistence','top3')=='heavy':
            raise ValueError('V4 uses c=1 and fixed persistence')
        self.variant = mode
        self.coupled = mode.endswith('-Coupled')
        self.cache = cache
        self.value_cache, self.witness_cache = {}, {}
        self.witness_epoch = 0
        self.stats = Stats()
        super().__init__(fronts,K,B,mode=MODES[mode],**opts)
        del self.front_specs
        if not self.coupled:
            del self._stable_counter, self.epoch
        self.stats.total_ms = self.build_ms
        self.stats.s_transient = self._transient_bytes_peak

    def _make_leaf(self, nid, front, old=None):
        t = perf_counter_ns()
        if self.coupled:
            leaf = super()._make_leaf(nid,front,old)
        else:
            rows = [(int(z[0]),int(z[1]),int(z[2]),z[3] if len(z)>3 else {}) for z in front]
            if any(min(z[:3])<0 for z in rows):
                raise ValueError('negative frontier coordinate')
            if not any(z[:3]==(0,0,0) for z in rows):
                rows.append((0,0,0,{}))
            # Stable input order suffices for exact coordinate ties.
            rows.sort(key=lambda z:(z[0],z[1],-z[2]))
            raw = np.asarray([z[:3] for z in rows],np.int32)
            upper = int(raw[:,2].max())
            self._ensure_u_max(upper)
            edges = slice_edges(self.universal_edges,upper)
            table,links = st.trim_leaf(raw,st.lookup(edges,upper),len(edges),int(raw[:,1].max()))
            mk,mb,up = _counts(table)
            leaf = ValueNode(nid,None,table,leaf_witnesses=[deepcopy(rows[i][3]) for i in links[:,0]],
                             max_k=mk,max_b=mb,upper=up)
        check_coords(leaf.table)
        self.stats.leaf_ms += _ms(t)
        self.stats.changed_leaves += 1
        return leaf

    def _align(self, a, b):
        t = perf_counter_ns()
        if self.coupled:
            (m,add,mask,_),_ = super()._alignment(a,b)
            keep = np.flatnonzero(mask).astype(np.int32)
        else:
            m,add,keep,_ = align_coords(a.table,b.table)
        q = len(m)-len(keep)
        s = self.stats
        s.q_u_sum += q
        s.q_u_denominator += len(m)
        s.q_u_max = max(s.q_u_max,q)
        s.align_ms += _ms(t)
        return m,add,keep

    def _phase_a(self, left, right, plan=None, retained=0):
        s = self.stats
        t = perf_counter_ns()
        _,edges,bucket,nk,bm = self._context(left,right)
        a,b = left.table,right.table
        ls,rs = st.offsets(a,left.max_k),st.offsets(b,right.max_k)
        le,re = st.run_end(a),st.run_end(b)
        weights = st.estimate_rows(ls,rs,nk)
        order,bounds = st.assigned_rows(weights,self.threads,True)
        args = (a,b,ls,rs,le,re,bm,bucket,edges,nk,order,bounds)
        temp = [bucket,ls,rs,le,re,weights,order,bounds]
        if plan is None:
            dense,indices,lengths,counts,ticks = st.scheduled_parallel(*args,True,0,True,False)
            s.total_pair_work += int(counts.sum())
            s.full_rows += nk+1
            temp.extend([counts,ticks])
        else:
            csr,axis,(mapping,add_ids,keep_ids) = plan
            changed = a if axis==0 else b
            keep,added = changed[keep_ids],changed[add_ids]
            ko = st.offsets(keep,int(keep[-1,0]) if len(keep) else 0)
            ao = st.offsets(added,int(added[-1,0]) if len(added) else 0)
            ke,ae = st.run_end(keep),st.run_end(added)
            dense,indices,lengths,counts = scheduled_diff(
                *args,csr.kernel_args()[:6],axis,mapping,keep_ids,add_ids,keep,added,ko,ao,ke,ae,
                self.tau,self.tau_add)
            work,inv,active,full,scans = map(int,counts.sum(axis=0))
            s.total_pair_work += work
            s.invalidated_cells += inv
            s.active_cells += active
            s.full_fallback_rows += full
            s.diff_rows += nk+1-full
            s.fallback_scan_rows += scans
            temp.extend([keep,added,ko,ao,ke,ae,counts])
        matrices = dense.nbytes+indices.nbytes+lengths.nbytes
        self._transient_bytes_peak = max(self._transient_bytes_peak,
            retained+matrices+sum(x.nbytes for x in temp))
        s.phase_a_ms += _ms(t)
        return dense,indices,lengths,bm

    def _pack(self,dense,left,right):
        t = perf_counter_ns()
        reps = SparseReps.from_dense(dense,None,len(left.table),len(right.table))
        self.stats.csr_ms += _ms(t)
        return reps

    def _finish(self,nid,left,right,old,persist,output,retained=0):
        dense,indices,lengths,bm = output
        t = perf_counter_ns()
        table,links = st.phase_b(dense,bm,indices,lengths)
        self.stats.phase_b_ms += _ms(t)
        check_coords(table)
        # Explicit bulk buffers in st.phase_b: untrimmed output, links, Fenwick tree.
        live = retained+dense.nbytes+indices.nbytes+lengths.nbytes
        self._transient_bytes_peak = max(self._transient_bytes_peak,
            live+20*indices.size+4*(bm+2)+links.nbytes)
        rep = self._pack(dense,left,right) if persist else None
        if rep is not None:
            self._transient_bytes_peak = max(self._transient_bytes_peak,
                live+links.nbytes+32*rep.n_active+8*len(dense))
        mk,mb,up = _counts(table)
        args = (nid,(left.node_id,right.node_id),table)
        kw = dict(left_index=links[:,0].copy(),right_index=links[:,1].copy(),
                  reps=rep,max_k=mk,max_b=mb,upper=up)
        self.stats.affected_value_nodes += 1
        self.stats.affected_nodes += 1
        if self.coupled:
            t = perf_counter_ns()
            hashes,exact,stable,versions = self._parent_metadata(left,right,table,links,old)
            self.stats.meta_ms += _ms(t)
            return Node(*args,hashes,stable,versions,exact,**kw)
        return ValueNode(*args,**kw)

    def _full_join(self,nid,left,right,persist=False,old=None):
        return self._finish(nid,left,right,old,persist,self._phase_a(left,right))

    def _repair_parent(self,nid,nodes,dirty):
        old = self.nodes[nid]
        l,r = old.children
        left,right = nodes[l],nodes[r]
        if old.reps is None:
            return self._full_join(nid,left,right,False,old)
        al = {axis:self._align(self.nodes[j],nodes[j])
              for axis,j in enumerate((l,r)) if j in dirty}
        retained = sum(x.nbytes for triple in al.values() for x in triple)
        rep = old.reps
        if len(al)==2:
            churn = sum((len(m)-len(keep)+len(add))/max(1,len(keep)+len(add))
                        for m,add,keep in al.values())
            if churn >= self.tau_bilateral:
                self.stats.bilateral_full_fallback += 1
                al.clear()
                return self._full_join(nid,left,right,True,old)
            self.stats.bilateral_two_step += 1
            # Keep every intermediate bucket. Never run dominance on step one.
            mid,idx,lens,_ = self._phase_a(left,self.nodes[r],(rep,0,al[0]),retained)
            rep = self._pack(mid,left,self.nodes[r])
            self._transient_bytes_peak = max(self._transient_bytes_peak,
                retained+mid.nbytes+idx.nbytes+lens.nbytes+rep.primary_bytes+32*rep.n_active+8*len(mid))
            del mid,idx,lens
            retained += rep.primary_bytes
            axis = 1
        else:
            axis = next(iter(al))
            if axis==0:
                self.stats.unilateral_L += 1
            else:
                self.stats.unilateral_R += 1
        result = self._phase_a(left,right,(rep,axis,al[axis]),retained)
        return self._finish(nid,left,right,old,True,result,retained)

    def update(self,changed_fronts,local_ms=0.):
        start = perf_counter_ns()
        self.stats = s = Stats(local_ms=local_ms)
        self._transient_bytes_peak = 0
        if not changed_fronts:
            s.total_ms = _ms(start)+local_ms
            return s
        if any(i<0 or i>=self.M for i in changed_fronts):
            raise IndexError('leaf outside topology')
        if self.coupled:
            self.epoch = self.witness_epoch+1
        nodes = self.nodes.copy()
        dirty = set()

        def install(i,node):
            nodes[i] = node
            old = self.nodes[i]
            check_coords(old.table)
            check_coords(node.table)
            if self.variant == 'NB-VW-NoStop':
                dirty.add(i)
                return
            same = np.array_equal(old.table,node.table)
            if self.coupled and same:
                same = np.array_equal(old.exact_ids,node.exact_ids)
            if same:
                s.early_stops += 1
            else:
                dirty.add(i)

        for i,front in changed_fronts.items():
            install(i,self._make_leaf(i,front,self.nodes[i]))
        for i in range(self.M,len(nodes)):
            l,r = self.children_by_id[i]
            if l in dirty or r in dirty or self.variant in ('FS','FB'):
                install(i,self._repair_parent(i,nodes,dirty))
        root = self.root_id
        if nodes[root] is not self.nodes[root]:
            self._prepare_queries(nodes[root])
            if not np.array_equal(nodes[root].table,self.nodes[root].table):
                self.value_cache.clear()
        self.nodes = nodes
        self.witness_epoch += 1
        self.witness_cache.clear()
        s.changed_nodes = len(dirty)
        s.invalidated_frac = s.invalidated_cells/max(1,s.active_cells)
        s.s_transient = self._transient_bytes_peak
        s.total_ms = _ms(start)+local_ms
        return s

    def query_value(self,K,B):
        key = (K,B)
        if self.cache and key in self.value_cache:
            return self.value_cache[key], self.witness_epoch
        root = self.nodes[self.root_id]
        j = self._query_index(root,int(K),int(B))
        value = int(root.table[j,2]) if j>=0 else 0
        if self.cache:
            self.value_cache[key] = value
        return value,self.witness_epoch

    def query(self,K,B):
        if not self.cache:
            # V3 query resolves every stack entry against the current self.nodes.
            v,w = super().query(K,B)
            return v,w,self.witness_epoch
        key = (K,B,self.witness_epoch)
        if key not in self.witness_cache:
            self.witness_cache[key] = super().query(K,B)
        v,w = self.witness_cache[key]
        return v,deepcopy(w),self.witness_epoch

    def memory_breakdown(self):
        seen = set()
        def native(obj):
            if id(obj) in seen:
                return 0
            seen.add(id(obj))
            size = sys.getsizeof(obj)
            if isinstance(obj,dict):
                size += sum(native(k)+native(v) for k,v in obj.items())
            elif isinstance(obj,(list,tuple)):
                size += sum(native(x) for x in obj)
            return size
        core = self.universal_edges.nbytes+self.nodes[self.root_id].query_rows.nbytes
        meta = R = labels = witnesses = leaf_bytes = 0
        for n in self.nodes:
            labels += len(n.table)
            core += n.table.nbytes+n.left_index.nbytes+n.right_index.nbytes
            if self.coupled:
                meta += sum(a.nbytes for a in (n.hashes,n.exact_ids,n.stable_ids,n.versions))
            if n.reps is not None:
                R += n.reps.primary_bytes
            if n.leaf_witnesses is not None:
                witnesses += len(n.leaf_witnesses)
                leaf_bytes += native(n.leaf_witnesses)
        epoch = sys.getsizeof(self.witness_epoch)
        core += leaf_bytes
        P = R+meta+epoch+core
        return dict(R=R,I_meta_v3=meta+epoch,epoch_bytes=epoch,I_core=core,
                    T=self._transient_bytes_peak,P=P,labels=labels,witnesses=witnesses,
                    bytes_per_label=P/labels,bytes_per_witness=P/witnesses,
                    leaf_bytes=leaf_bytes,native_bytes_per_witness=leaf_bytes/witnesses)

    def metrics(self):
        return self.memory_breakdown()

    def snapshot(self):
        return dict(root_table=self.nodes[self.root_id].table.copy(),witness_epoch=self.witness_epoch,
                    **self.memory_breakdown())

