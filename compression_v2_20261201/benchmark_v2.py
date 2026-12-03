"""Reproduce V1 inputs and run isolated V2 workers under Windows file locks."""
import sys
sys.dont_write_bytecode = True
import os
import importlib.util
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from random import Random
from time import perf_counter

for thread_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[thread_env] = "1"

from algorithms import CheckpointIndex, StreamingIndex, merge, find_label, values_only
import numpy as np

ROOT = Path(__file__).resolve().parent
V1 = ROOT.parent/"compression_discovery_20261201"
sys.path.insert(0,str(V1))
legacy_spec = importlib.util.spec_from_file_location("v1_compression", V1/"compression.py")
legacy = importlib.util.module_from_spec(legacy_spec)
sys.modules[legacy_spec.name] = legacy
legacy_spec.loader.exec_module(legacy)
# Python 3.14 also has a standard-library package named compression.
# Resolve V1's historical name without shadowing that package for later imports.
standard_compression = sys.modules.get("compression")
sys.modules["compression"] = legacy
try:
    import run as previous
finally:
    if standard_compression is None:
        del sys.modules["compression"]
    else:
        sys.modules["compression"] = standard_compression
BudgetIndex, dense_index, dense_step, warmup = legacy.BudgetIndex, legacy.dense_index, legacy.dense_step, legacy.warmup

core = previous.core
OUT = ROOT/"experiments_v2"
PLAN = ROOT/"protocol_v2.json"
METHODS = ("old_dense","dense_packed","route_milp","frontier_milp","stream","checkpoint",
           "tree_50000","tree_10000","tree_5000","tree_1000")
EPS = (50000,10000,5000,1000)


@contextmanager
def lock(name):
    import fcntl
    with (ROOT/name).open("a+b") as fp:
        if fp.tell()==0:
            fp.write(b"0")
            fp.flush()
        fp.seek(0)
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Benchmark lock in use: {name}") from exc
        try:
            yield
        finally:
            fp.seek(0)
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)


def inputs(label):
    return OUT/f"input_{label}.json"


def queries(label):
    return OUT/f"queries_{label}.json"


def note(message):
    print(message,flush=True)
    with (ROOT/"PROGRESS.md").open("a",encoding="utf8") as f:
        f.write("\n- "+message+"\n")


def frozen():
    specs = previous.load(V1/"protocol_compression.json")["cases"]
    meta = []
    for spec in specs:
        label=spec["label"]
        inst=previous.load(V1/"experiments"/inputs(label).name)
        qs=previous.load(V1/"experiments"/queries(label).name)
        assert previous.sha(V1/"experiments"/inputs(label).name)==spec["input_sha256"]
        assert previous.sha(V1/"experiments"/queries(label).name)==spec["queries_sha256"]
        meta.append((label,inst,spec["envelope"],qs))
    label="ultra80_seed1301"
    inst=previous.stress(size=6,seed=1301,clusters=80)
    rng=Random(741301)
    inst.costs={e:rng.randint(127,2047) for e in sorted(inst.contacts)}
    inst.weights={p:w*100+rng.randrange(100) for p,w in sorted(inst.weights.items())}
    b_ref=sum(min(inst.cost(p,r) for r in rs) for p,rs in inst.routes.items())
    n=len(inst.routes)
    points=[(n*k//100,b_ref*b//100) for k in (25,35,45,55,65,75,85,100)
            for b in (30,45,60,75,90,100,110,120)]
    rng.shuffle(points)
    envelope=[n,b_ref*120//100]
    meta.append((label,asdict(inst),envelope,points[:32]))
    cases=[]
    for label,inst,envelope,qs in meta:
        for path,obj in ((inputs(label),inst),(queries(label),qs)):
            if path.exists():
                assert previous.load(path)==previous.load_roundtrip(obj)
            else:
                previous.save(path,obj)
        assert len(set(map(tuple,qs)))==32
        assert all(k<=envelope[0] and b<=envelope[1] for k,b in qs)
        cases.append(dict(label=label,n=len(inst["routes"]),envelope=envelope,ultra=label.startswith("ultra"),
                          input_sha256=previous.sha(inputs(label)),queries_sha256=previous.sha(queries(label))))
    plan=dict(cases=cases, methods=METHODS, repeats=3, epsilon_ppm=EPS, threads=1,
              guards=dict(old_retained_bytes=previous.MAX_OLD_ARRAY_BYTES, grid_cells=12_000_000,
                          stream_pairs=600_000_000,stream_layer_labels=5_000_000, stream_soft_seconds=22,
                          worker_seconds=75, point_milp_seconds=.6),
              ultra=dict(seed=1301,range_cost=[127,2047],priority_multiplier=100,regions=80),
              compiler="common tiny warmup for every worker, then steady-state timing",
              reference="frozen V1 certified objectives where available; V2 exact witnesses and MILP bounds otherwise",
              additional_reference=dict(ultra_point_limit=6,optimizes="all 32 only if any optimum remains unresolved"),
              checks=dict(theory="clamped envelopes, full witnesses, multiplication bound with rational comparisons",
                          thresholds=dict(ultra_max_structure_bytes=50*2**20,path_crossover_at_most=5)),
              hashes={str(p.relative_to(ROOT.parent)):previous.sha(p) for p in
                      [Path(__file__), ROOT/"algorithms.py", ROOT/"test_v2.py", V1/"run.py",
                       V1/"compression.py", V1/"protocol_compression.json",
                       V1/"冲击顶会规约.md",previous.OLD/"benchmark.py",
                       ROOT.parent/"v10_pilot/pilot_core.py"]})
    if PLAN.exists():
        assert previous.load(PLAN)==previous.load_roundtrip(plan)
    else:
        previous.save(PLAN,plan)
        note("V2 cases, envelopes, queries, guards and hashes frozen before timed runs.")
    return plan


def init_paths():
    previous.EXP=OUT
    previous.input_path=inputs
    previous.query_path=queries


def compile_kernels(inst,k,b):
    warmup()
    f=[[(0,0,0,{}),(1,1,4,{"p":("e",)})]]*2
    StreamingIndex(f,2,2).query(1,1)
    StreamingIndex(f,2,2,50000,True).query(1,1)
    CheckpointIndex(f,2,2,dense_index,dense_step).query(1,1)


def worker(label, method, repeat, k, b):
    init_paths()
    inst=previous.get_inst(label)
    t=perf_counter()
    compile_kernels(inst,k,b)
    warm_ms=(perf_counter()-t)*1000
    import gc,psutil
    gc.collect()
    proc=psutil.Process()
    result=dict(method=method,repeat=repeat,status="complete",queries=[],warmup_ms=warm_ms)
    print("READY",flush=True)
    assert input()=="GO"
    started=perf_counter()
    try:
        if method=="old_dense":
            space=(len(core.decomposition(inst))+2)*(k+1)*(b+1)*4
            result["projected_bytes"]=space
            if space>previous.MAX_OLD_ARRAY_BYTES:
                raise MemoryError("old raw-envelope preflight")
            surface, diag=core.response_surface(inst,k,b)
            result["structure_bytes"]=diag["value_and_parent_bytes"]
            solve=lambda kk,bb:core.surface_query(inst,surface,kk,bb)
        elif method in ("route_milp","frontier_milp","reference_milp"):
            model=previous.old.FrontierMILP(inst,k,b) if method=="frontier_milp" else core.ReusableMILP(inst)
            if method=="frontier_milp":
                solve=model.solve
            else:
                limit=6 if method=="reference_milp" else .6
                solve=lambda kk,bb:model.solve(kk,bb,limit=limit)
        else:
            fronts=previous.exact_fronts(inst,k,b)
            local_end=perf_counter()
            result["local_ms"]=(local_end-started)*1000
            if method=="dense_packed":
                km=bm=0
                parent_bytes=0
                for front in fronts:
                    km=min(k,km+max(x[0] for x in front))
                    bm=min(b,bm+max(x[1] for x in front))
                    a=(km+1)*(bm+1)
                    parent_bytes+=(a+1)//2 if len(front)<=15 else a
                result.update(projected_bytes=8*a+parent_bytes, root_bytes=8*a, parent_bytes=parent_bytes)
                if a>12_000_000:
                    raise MemoryError("V1 packed dense grid preflight")
                alg=BudgetIndex(fronts,k,b,"dense_packed")
                assert alg.array_bytes==result["projected_bytes"]
            elif method=="checkpoint":
                alg=CheckpointIndex(fronts,k,b,dense_index,dense_step)
                result.update(root_bytes=alg.value.nbytes+alg.cell.nbytes, segment=alg.segment,
                              checkpoints=len(alg.checkpoints))
            else:
                alg=StreamingIndex(fronts,k,b,0 if method=="stream" else int(method.split("_")[1]),method!="stream")
                result.update(merge_pairs=alg.generated,max_labels=alg.max_output,
                              envelope_moves=alg.envelope_moves, height=alg.height)
            result["structure_bytes"]=alg.array_bytes
            def solve(kk,bb):
                value,assignment=alg.query(kk,bb)
                ans=core.checked(inst,assignment,kk,bb)
                assert ans["value"]==value
                return ans
        result["pre_ms"]=(perf_counter()-started)*1000
        result["retained_rss_bytes"]=proc.memory_info().rss
        if method.endswith("_milp"):
            lp=model.h.getLp()
            m=lp.a_matrix_
            result["structure_bytes"]=8*(3*lp.num_col_+2*lp.num_row_+len(m.value_))+4*(len(m.index_)+len(m.start_))
        # Query file is loaded only after construction.
        frozen_queries=previous.load(queries(label))
        elapsed=result["pre_ms"]
        for kk,bb in frozen_queries:
            now=perf_counter()
            sol=solve(kk,bb)
            previous.independent(inst,sol,kk,bb)
            sol.setdefault("optimal",not method.startswith("tree_"))
            ms=(perf_counter()-now)*1000
            elapsed+=ms
            result["queries"].append(dict(K=kk,B=bb,solution=sol,query_ms=ms,cumulative_ms=elapsed))
    except (core.Guard,MemoryError,TimeoutError) as exc:
        result.update(status="guard",reason=str(exc),guard_ms=(perf_counter()-started)*1000)
    print("DONE",flush=True)
    assert input()=="SAVE"
    previous.save(OUT/f"run_{label}_{method}_{repeat}.json",result)


def main():
    with lock("dispatch.lock"):
        init_paths()
        plan=frozen()
        previous.enumerate_check(plan)
        previous.__file__=__file__
        for i,case in enumerate(plan["cases"]):
            for j in range(3):
                offset=(i+j)%len(METHODS)
                for method in METHODS[offset:]+METHODS[:offset]:
                    previous.isolated(case,method,j)
                note(f"{case['label']} repeat {j+1} saved")
            if case["ultra"]:
                solved=set()
                for method in ("route_milp","frontier_milp","stream","dense_packed"):
                    for repeat in range(3):
                        record=previous.load(OUT/f"run_{case['label']}_{method}_{repeat}.json")
                        solved.update(i for i,q in enumerate(record["queries"]) if q["solution"]["optimal"])
                if len(solved)<32:
                    previous.isolated(case,"reference_milp",0)
                    note(f"{case['label']} extra certificate run saved")


if __name__=="__main__":
    if len(sys.argv)>1:
        _,_,case,method,rep,k,b=sys.argv
        with lock("worker.lock"):
            worker(case,method,int(rep),int(k),int(b))
    else:
        main()
