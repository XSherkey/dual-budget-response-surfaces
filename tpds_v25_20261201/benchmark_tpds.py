"""Freeze TPDS cases then run one timed worker at a time."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from time import perf_counter
from contextlib import contextmanager
import gc
import os
import socket
from collections import Counter

ROOT=Path(__file__).resolve().parent
V2=ROOT.parent/"compression_v2_20261201"
OUT=ROOT/"experiments_tpds"
sys.path.insert(0,str(V2))
import benchmark_v2 as v2
from hybrid import HybridIndex
from baselines import ColumnSearch
from row_accumulator import RowIndex
from edge_data import calibrate,synthesize,workloads
from solver import greedy
import psutil

prior=v2.previous
core=v2.core
POINT_SECONDS={"repair":.6,"systems":.06}
BASE=("old_dense","dense_packed","route_milp","frontier_milp","greedy","mmkp","dual_cold","dual_warm")
BLOCKS=(1,2,4,8)
EPS=(50000,10000,5000)
REPAIR=(*BASE,"row_v2_50000",*(f"hybrid_{b}_{e}" for b in BLOCKS for e in EPS),"unpruned_4_10000")
SYSTEMS=(*BASE,"hybrid_4_50000","hybrid_4_10000","hybrid_4_5000")
PREFIX=(1,8,16,32,64,128)


def setup_paths():
    prior.EXP=OUT
    prior.input_path=lambda label: OUT/f"input_{label}.json"
    prior.query_path=lambda label: OUT/f"queries_{label}.json"


def save_frozen(path,data):
    if path.exists():
        assert prior.load(path)==prior.load_roundtrip(data),str(path)
    else:
        prior.save(path,data)


def plan(stage):
    def register(label,inp,envelope,qs,workload=""):
        paths=[prior.input_path(label),prior.query_path(label)]
        for path,data in zip(paths,(inp,qs)):
            save_frozen(path,data)
        assert all(0<=k<=envelope[0] and 0<=b<=envelope[1] for k,b in qs)
        return dict(label=label,envelope=envelope,workload=workload,query_count=len(qs),
                    task_count=len(inp["routes"]), input_sha256=prior.sha(paths[0]),query_sha256=prior.sha(paths[1]))
    cases=[]
    if stage=="repair":
        reference=prior.load(V2/"protocol_v2.json")
        for c in reference["cases"]:
            label=c["label"]
            if not label.startswith(("stress80","ultra80")):
                continue
            x,y=V2/"experiments_v2"/f"input_{label}.json",V2/"experiments_v2"/f"queries_{label}.json"
            assert prior.sha(x)==c["input_sha256"] and prior.sha(y)==c["queries_sha256"]
            cases.append(register(label,prior.load(x),c["envelope"],prior.load(y)))
    else:
        trace=calibrate(prior.save,prior.load)
        for clusters,families in [(16,(False,True)), (40,(True,)), (80,(True,)), (120,(False,True))]:
            for corr in families:
                seed=24000+clusters*10+int(corr)
                instance=synthesize(clusters,seed,corr,trace,prior.Instance)
                envelope,workload=workloads(instance,seed+67)
                for kind,qs in workload.items():
                    cases.append(register(instance["label"]+"_"+kind,instance,envelope,qs,kind))
    methods=REPAIR if stage=="repair" else SYSTEMS
    files=[Path(__file__),ROOT/"hybrid.py",ROOT/"baselines.py",ROOT/"edge_data.py",
           V2/"benchmark_v2.py",V2/"algorithms.py",V2/"row_accumulator.py",
           v2.V1/"compression.py",v2.V1/"run.py",
           ROOT.parent/"v10_pilot/pilot_core.py",ROOT.parent/"v7/experiments/solver.py"]
    protocol=dict(stage=stage,cases=cases,methods=methods,block_sizes=BLOCKS,epsilon_ppm=EPS,
                  prefixes=PREFIX,repeats=3,threads=1,point_limit_sec=POINT_SECONDS[stage],
                  global_decision="construction API receives only instance and maximum envelope",
                  proof_reference="historical V2 certified values or fresh solver certificates and valid upper bounds",
                  greedy="route utility per cost",
                  guards=dict(old_bytes=prior.MAX_OLD_ARRAY_BYTES,dense_cells=12_000_000,deadline_between_joins_sec=12,
                              visited_candidates=900_000_000,worker_deadline_sec=75),
                  sources={str(p.relative_to(ROOT.parent)):prior.sha(p) for p in files},
                  trace=dict(archive_sha256=prior.sha(ROOT/"sources/pai_task_table.tar.gz"),
                             source="Alibaba PAI GPU 2020 task table; synthetic schedules sample the filtered trace"),
                  software=dict(highs=core.highspy.Highs().version(), numpy=core.np.__version__,
                                python=sys.version.split()[0], psutil=psutil.__version__,host=socket.gethostname()))
    save_frozen(ROOT/f"protocol_{stage}.json",protocol)
    return protocol


def compiled():
    v2.compile_kernels(None,0,0)
    example=[[(0,0,0,{}),(1,3,8,{"p":("e",)})]]*2
    HybridIndex(example,2,5,10000,2).query(1,4)
    for method in ("dual_cold","mmkp"):
        ColumnSearch(example,method).solve(1,4)
    RowIndex(example,2,5,50000,True).query(1,4)


def worker(label,method,rep,K,B):
    setup_paths()
    stage="systems" if label.startswith("edge") else "repair"
    limit=POINT_SECONDS[stage]
    inst=prior.get_inst(label)
    t=perf_counter()
    compiled()
    warm=(perf_counter()-t)*1000
    gc.collect()
    proc=psutil.Process()
    print("READY",flush=True)
    assert input()=="GO"
    started=perf_counter()
    out=dict(method=method,status="complete",rep=rep,queries=[],warm_ms=warm)
    try:
        if method=="old_dense":
            estimate=(len(core.decomposition(inst))+2)*(K+1)*(B+1)*4
            out["projected_bytes"]=estimate
            if estimate>prior.MAX_OLD_ARRAY_BYTES:
                raise MemoryError("old dense allocation estimate")
            surface,meta=core.response_surface(inst,K,B)
            out["structure_bytes"]=meta["value_and_parent_bytes"]
            solve=lambda k,b:core.surface_query(inst,surface,k,b)
        elif method in ("route_milp","frontier_milp"):
            model=core.ReusableMILP(inst) if method=="route_milp" else prior.old.FrontierMILP(inst,K,B)
            if method=="frontier_milp":
                model.h.setOptionValue("time_limit",limit)
            solve=model.solve if method=="frontier_milp" else lambda k,b:model.solve(k,b,limit=limit)
        elif method=="greedy":
            solve=lambda k,b:greedy(inst,k,b,efficiency=True)
        else:
            fronts=prior.exact_fronts(inst,K,B)
            out["local_ms"]=(perf_counter()-started)*1000
            out["frontier_sizes"]=[len(f) for f in fronts]
            if method=="dense_packed":
                k_end=b_end=total=0
                for front in fronts:
                    k_end=min(K,k_end+max(x[0] for x in front))
                    b_end=min(B,b_end+max(x[1] for x in front))
                    cells=(k_end+1)*(b_end+1)
                    total+=(cells+1)//2 if len(front)<=15 else cells
                out["projected_bytes"]=total+8*cells
                if cells>12_000_000:
                    raise MemoryError("packed grid guard")
                model=v2.BudgetIndex(fronts,K,B,"dense_packed")
            elif method=="row_v2_50000":
                model=RowIndex(fronts,K,B,50000,True)
            elif method.startswith(("hybrid","unpruned")):
                mode,block,ppm=method.split("_")
                model=HybridIndex(fronts,K,B,int(ppm),int(block),mode=="hybrid")
                out.update(visited=model.visited,jumped=model.jumped,skipped=model.skipped,
                           height=model.height,max_labels=model.max_labels)
            else:
                model=ColumnSearch(fronts,method)
            out["structure_bytes"]=model.array_bytes
            def solve(k,b):
                if isinstance(model,ColumnSearch):
                    value,witness,details=model.solve(k,b)
                else:
                    value,witness=model.query(k,b)
                    details={}
                result=core.checked(inst,witness,k,b)
                assert result["value"]==value
                return {**result,**details}
        out["pre_ms"]=(perf_counter()-started)*1000
        out["retained_rss_bytes"]=proc.memory_info().rss
        if method.endswith("_milp"):
            lp=model.h.getLp()
            matrix=lp.a_matrix_
            out["structure_bytes"]=8*(3*lp.num_col_+2*lp.num_row_+len(matrix.value_))+4*(len(matrix.index_)+len(matrix.start_))
        # The query file is opened only after index/model construction.
        total=out["pre_ms"]
        for k,b in prior.load(prior.query_path(label)):
            t=perf_counter()
            result=solve(k,b)
            result.setdefault("optimal",method in ("old_dense","dense_packed"))
            prior.independent(inst,result,k,b)
            elapsed=(perf_counter()-t)*1000
            total+=elapsed
            out["queries"].append(dict(K=k,B=b,query_ms=elapsed,cumulative_ms=total,solution=result))
    except (core.Guard,MemoryError,TimeoutError) as exc:
        out.update(status="guard",reason=str(exc),guard_ms=(perf_counter()-started)*1000)
    print("DONE",flush=True)
    assert input()=="SAVE"
    prior.save(OUT/f"run_{label}_{method}_{rep}.json",out)


def main(stages):
    setup_paths()
    prior.__file__=__file__
    with v2.lock("dispatch.lock"):
        for stage in stages:
            protocol=plan(stage)
            print(f"Frozen {stage} with {len(protocol['cases'])} cases",flush=True)
            methods=tuple(protocol["methods"])
            for i,c in enumerate(protocol["cases"]):
                for rep in range(3):
                    shift=(i+rep)%len(methods)
                    for method in methods[shift:]+methods[:shift]:
                        prior.isolated(c,method,rep)
                    line=f"{c['label']} repetition {rep+1} saved"
                    with (ROOT/"PROGRESS.md").open("a",encoding="utf8") as f:
                        f.write("\n- "+line+"\n")
                    print(line,flush=True)


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="worker":
        _,_,label,m,r,k,b=sys.argv
        with v2.lock("worker.lock"):
            worker(label,m,int(r),int(k),int(b))
    else:
        main(sys.argv[1:] or ["repair","systems"])
