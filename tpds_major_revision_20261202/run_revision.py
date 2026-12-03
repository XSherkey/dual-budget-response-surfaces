"""Resume frozen, isolated and CPU-affinity constrained measurements."""
from bootstrap import ROOT,OUT,PREVIOUS,core,prior,v2
from affinity import bind
from cloud_design import design
from parallel_index import ParallelIndex,run_end
from algorithms import StreamingIndex,CheckpointIndex
from exact_ablation import DensePacked,exact_fronts,local_grid,BYTE_LIMIT,CELL_LIMIT
from parallel_baselines import ParallelSearch
from workloads import front_gang,check_gang,greedy_gang
from solver_timing import TimedSolver
from solver import greedy
from numba import set_num_threads
from time import perf_counter,sleep
from pathlib import Path
from threading import Thread
from collections import deque
from random import Random
import gzip
import json
import os
import subprocess
import sys
import psutil
import numpy as np

SOURCES=["run_revision.py","bootstrap.py","affinity.py","design.py","cloud_design.py","solver_timing.py","parallel_index.py",
         "exact_ablation.py","../tpds_final_20261201/parallel_baselines.py","../tpds_final_20261201/workloads.py",
         "../compression_v2_20261201/algorithms.py","../compression_v2_20261201/benchmark_v2.py",
         "../v10_pilot/pilot_core.py","../v7/experiments/solver.py","../tpds_v25_20261201/edge_data.py"]
DENSE=("naive","crop","pack","window")
PRICES=("dual_cold","dual_warm","mmkp")
SEED=[[(0,0,0,{}),(1,1,100,{"p":("r",)}),(1,2,101,{"p":("s",)})]]*5


def make(j,inst,fs,k,b):
    m,p,stage=j["method"],j["p"],j["stage"]
    if m in DENSE:
        return DensePacked(fs,k,b,p,mode=m)
    if m in PRICES:
        return ParallelSearch(fs,m,p)
    if m=="checkpoint":
        return CheckpointIndex(fs,k,b,v2.dense_index,v2.dense_step)
    if m=="sparse":
        return StreamingIndex(fs,k,b)
    if m=="greedy":
        return None
    if m.startswith(("path","col")) or m in ("lp","lp_path","reference","one"):
        actual=m
        if m.startswith("path") and isinstance(inst,dict):
            actual="col"+m[4:]
        if m=="one":
            actual="col1000"
        return TimedSolver(inst,fs,p,actual)
    block=2 if j["label"] in ("corr","new_corr","corr16","corr80","corr160") else 4
    if m.startswith("b") and m[1:].isdigit():
        block=int(m[1:])
    period=(int(m[1:]) if m in ("r1","r3","r4") else 2) if stage=="topology" and m not in ("balanced","chain") else None
    if stage=="topology" and m in ("r1","r3","r4"):
        block=2
    return ParallelIndex(fs,k,b,50000,block,p,runs=m!="point",period=period,lpt=m!="static",
                         sort_rows=m not in ("static","lpt"),shape=m if m in ("balanced","chain") else "hybrid",
                         profile=stage=="scale")


def projected_dense(fs,k,b,mode):
    nk=nb=parents=0
    for front in fs:
        nk=min(k,nk+max(x[0] for x in front))
        nb=min(b,nb+max(x[1] for x in front))
        if mode=="naive":
            nk,nb=k,b
        width=32 if mode in ("naive","crop") or len(front)>65535 else 4 if len(front)<=15 else 8 if len(front)<=254 else 16
        cells=(nk+1)*(nb+1)
        parents+=(cells*width+7)//8
    return dict(assigned_parent_bytes=parents,root_cells=cells,logical_bytes=parents+8*cells,
                byte_guard=BYTE_LIMIT,cell_guard=CELL_LIMIT)


def frontier_stats(fs):
    sizes=list(map(len,fs))
    covered=[]
    utility=sum(max(z[2] for z in f) for f in fs)
    for f in fs:
        a=np.asarray(sorted(z[:3] for z in f),np.int32)
        end=run_end(a)
        i=0
        while i<len(end):
            n=int(end[i])-i
            if n>1:
                covered.append(n)
            i+=n
    return dict(min=min(sizes),max=max(sizes),total=sum(sizes),covered=sum(covered),spans=covered,utility=utility)


def write(path,obj,freeze=False):
    if freeze and path.exists():
        assert prior.load(path)==prior.load_roundtrip(obj),str(path)
        return
    tmp=path.with_suffix(path.suffix+".tmp")
    prior.save(tmp,obj)
    tmp.replace(path)


def raw_path(job):
    return OUT/f"{job['key']}.json.gz"


def dump_raw(path,obj):
    tmp=path.with_suffix(".tmp")
    with gzip.open(tmp,"wt",encoding="utf8",compresslevel=1) as f:
        json.dump(obj,f,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    tmp.replace(path)


def load_instance(spec):
    path=OUT/spec["path"]
    assert prior.sha(path)==spec["sha"]
    data=prior.load(path)
    if spec["gang"]:
        return data
    data["routes"]={p:tuple(map(tuple,rs)) for p,rs in data["routes"].items()}
    return prior.Instance(**data)


def warm(j):
    m=j["method"]
    if m not in ("greedy",) and not m.startswith("path"):
        a=lambda x:np.array(x,np.int32)
        local_grid(1,1,2,a([0,1]),a([1]),a([2]),a([[0]]),a([1]),a([1]))
    if m in DENSE or m in PRICES or m=="checkpoint" or m=="sparse" or m in (
            "index","point","balanced","chain","b1","b2","b4","b8","r1","r3","r4","lpt","static"):
        import parallel_index as mod
        saved=mod.BATCH_TRIGGER
        model=make(j,None,SEED,5,10)
        model.query(2,3)
        if isinstance(model,ParallelIndex):
            # Compile the batched stage and its serial worker on bounded inputs.
            mod.BATCH_TRIGGER=20
            try:
                make(j,None,SEED,5,10).query(2,3)
            finally:
                mod.BATCH_TRIGGER=saved


def read_run(path):
    with gzip.open(path,"rt",encoding="utf8") as f:
        return json.load(f)


def worker(key):
    with v2.lock("worker.lock"):
        protocol=prior.load(ROOT/"protocol_revision.json")
        j=next(x for x in protocol["jobs"] if x["key"]==key)
        spec=protocol["datasets"][j["label"]]
        k,b=spec["env"]
        p,m=j["p"],j["method"]
        cpus=bind(p)
        set_num_threads(p)
        inst=load_instance(spec)
        gang=spec["gang"]
        t=perf_counter()
        warm(j)
        rec=dict(job=j,status="complete",warm_ms=(perf_counter()-t)*1000,cpus=cpus,queries={})
        print("READY",flush=True)
        assert input()=="GO"
        start=perf_counter()
        try:
            fs=front_gang(inst) if gang else None if m.startswith("path") or m=="greedy" else exact_fronts(core,inst,k,b,p)
            rec["local_ms"]=(perf_counter()-start)*1000
            if m in DENSE:
                rec["preflight"]=projected_dense(fs,k,b,m)
            model=make(j,inst,fs,k,b)
            rec["build_ms"]=(perf_counter()-start)*1000
            rec["logical_bytes"]=getattr(model,"array_bytes",None)
            if fs:
                rec["frontiers"]=frontier_stats(fs)
            if isinstance(model,ParallelIndex):
                rec.update(labels=model.root_labels,max_labels=model.max_labels,max_exact=model.max_untrimmed,
                           slots=model.max_buffer_slots,work=model.work,phase_a=1000*model.phase_a_s,
                           phase_b=1000*model.phase_b_s,blocks=1000*model.block_s,partition_ms=model.partition_ms,
                           concentration=model.max_worker_fraction,worker_profiles=model.worker_profiles)
            rec["retained_rss_bytes"]=psutil.Process().memory_info().rss
            write(OUT/f"{key}.setup.json",{x:y for x,y in rec.items() if x!="queries"})
            query_file=OUT/j["query"]
            assert prior.sha(query_file)==protocol["queries"][j["query"]]
            orders=prior.load(query_file)
            if isinstance(orders,list):
                orders={"default":orders}
            names=list(orders)
            shift=j["rep"]%len(names)
            for name in names[shift:]+names[:shift]:
                if m=="dual_warm":
                    model.prices=(0.,0.)
                lines=[]
                rec["queries"][name]=lines
                for a,c in orders[name]:
                    t0=perf_counter()
                    if isinstance(model,TimedSolver):
                        ans=model.query(a,c)
                    elif m=="greedy" and not gang:
                        ans=greedy(inst,a,c,efficiency=True)
                    else:
                        result=greedy_gang(fs,a,c) if m=="greedy" else model.query(a,c)
                        val,witness=result[:2]
                        ans=dict(value=val,assignment=witness,optimal=m in (*DENSE,"checkpoint","sparse"))
                        if len(result)>2:
                            ans.update(result[2])
                    t1=perf_counter()
                    if "assignment" in ans:
                        if gang:
                            independent=check_gang(inst,ans["assignment"],a,c)
                        else:
                            independent=core.checked(inst,ans["assignment"],a,c)
                            prior.independent(inst,independent,a,c)
                        assert independent["value"]==ans["value"]
                        ans.update(independent)
                    t2=perf_counter()
                    lines.append(dict(K=a,B=c,pure_ms=1000*(t1-t0),check_ms=1000*(t2-t1),answer=ans))
        except (core.Guard,MemoryError,TimeoutError) as exc:
            rec.update(status="guard",reason=str(exc),elapsed_ms=1000*(perf_counter()-start))
        print("DONE",flush=True)
        assert input()=="SAVE"
        dump_raw(raw_path(j),rec)


def isolate(j):
    path=raw_path(j)
    metric=OUT/f"{j['key']}.rss.json"
    if path.exists() and metric.exists():
        return
    args=[sys.executable,str(Path(__file__)),"worker",j["key"]]
    with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,encoding="utf8",errors="replace",bufsize=1,
                          env={**os.environ,"PYTHONUTF8":"1"}) as child:
        output=deque(maxlen=80)
        def reader():
            for line in child.stdout:
                output.append(line.strip())
        thread=Thread(target=reader,daemon=True)
        thread.start()
        proc=psutil.Process(child.pid)

        def expect(mark,seconds,sample=False):
            until=perf_counter()+seconds
            peak=0
            samples=0
            while perf_counter()<until:
                if mark in output:
                    return peak,samples
                if child.poll() is not None:
                    thread.join(1)
                    raise RuntimeError(f"worker exited {child.returncode}")
                if sample:
                    try:
                        peak=max(peak,proc.memory_info().rss)
                    except psutil.NoSuchProcess:
                        pass
                    samples+=1
                sleep(.005)
            raise TimeoutError(f"worker timeout: {mark}")
        try:
            expect("READY",120)
            first=proc.memory_info().rss
            child.stdin.write("GO\n")
            child.stdin.flush()
            peak,n=expect("DONE",900,True)
            child.stdin.write("SAVE\n")
            child.stdin.flush()
            if child.wait(50)!=0:
                raise RuntimeError("save failed")
            write(metric,dict(peak_rss_bytes=max(peak,first),starting_rss_bytes=first,samples=n))
        except (OSError,RuntimeError,TimeoutError,subprocess.TimeoutExpired,psutil.Error) as exc:
            if child.poll() is None:
                child.kill()
                child.wait(15)
            thread.join(1)
            dump_raw(path,dict(job=j,status="error",reason=str(exc),log=list(output),queries={}))
            write(metric,dict(peak_rss_bytes=None))


def main(stages):
    with v2.lock("dispatch.lock"):
        protocol=design(write)
        protocol["sources"]={x:prior.sha(ROOT/x) for x in SOURCES}
        write(ROOT/"protocol_revision.json",protocol,True)
        if stages==["freeze"]:
            print(len(protocol["jobs"]),flush=True)
            return
        order=["legacy","dense","interval","topology","size","scale","expand","bounds","limits","order","gang"]
        for stage in order:
            if stages and stage not in stages:
                continue
            for j in protocol["jobs"]:
                if j["stage"]!=stage:
                    continue
                isolate(j)
                with (ROOT/"PROGRESS.md").open("a",encoding="utf8") as f:
                    f.write(f"\n- 已落盘 {j['key']}\n")
                print(j["key"],flush=True)


if __name__=="__main__":
    if sys.argv[1:2]==["worker"]:
        worker(sys.argv[2])
    else:
        main(sys.argv[1:])

