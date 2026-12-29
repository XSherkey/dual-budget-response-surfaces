"""Query-local geometric Pareto DP for the task-count / integer cost model.

Each group can be skipped. The count dimension is bounded by the number
of tasks. With H trims (including leaves), each trim preserves count,
never increases cost and loses at most a factor 1+epsilon/H in utility.
Induction over the balanced tree gives (1+epsilon/H)^(-H) >= 1-epsilon.
The shared join implementation uses integer lookups for the given envelopes.
"""
import sys
from copy import deepcopy
from vw_decoupled_index import VWDecoupledIndex


def native_bytes(obj, seen=None):
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    n = sys.getsizeof(obj)
    if isinstance(obj,dict):
        n += sum(native_bytes(k,seen)+native_bytes(v,seen) for k,v in obj.items())
    elif isinstance(obj,(list,tuple)):
        n += sum(native_bytes(v,seen) for v in obj)
    return n


class PerQueryFPTAS:
    """Borrow immutable local inputs. Never reuse a DP across budgets."""
    def __init__(self, fronts, *, threads=1, ppm=50_000, measure=False):
        if not 0 <= ppm < 1_000_000 or not fronts:
            raise ValueError('invalid tolerance or empty instance')
        self.fronts, self.threads, self.ppm = fronts, threads, ppm
        self.measure, self.workspace, self.solves = measure, 0, 0

    def query(self,K,B):
        if min(K,B)<0:
            raise ValueError('negative budget')
        clipped = [[z for z in f if z[0]<=K and z[1]<=B] for f in self.fronts]
        self.u_q = sum(int(max((z[2] for z in f),default=0)) for f in clipped)
        # Same leaf trim, LPT, interval merging, parallel row sort and skyline as FB.
        dp = VWDecoupledIndex(clipped,K,B,mode='FB',ppm=self.ppm,
                              threads=self.threads,u_max=self.u_q)
        self.solves += 1
        if self.measure:
            m = dp.memory_breakdown()
            self.workspace = max(self.workspace,m['P']+m['T'])
        return dp.query(K,B)[:2]

    def memory_breakdown(self):
        # Exclude borrowed input frontiers for every method in Suite E.
        p = native_bytes(self.cache) if hasattr(self,'cache') else 0
        return dict(R=0,I_meta_v3=0,I_core=p,P=p,T=self.workspace)


class MemoizedPerQueryFPTAS(PerQueryFPTAS):
    def __init__(self,fronts,**kw):
        super().__init__(fronts,**kw)
        self.cache = {}

    def query(self,K,B):
        key = K,B
        if key not in self.cache:
            self.cache[key] = super().query(K,B)
        v,w = self.cache[key]
        return v,deepcopy(w)

    def replace_fronts(self,fronts):
        self.fronts = fronts
        self.cache.clear()
