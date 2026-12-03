"""Freeze inputs, isolate each timed run, and retain all outcomes."""
import sys
sys.dont_write_bytecode = True
import gc
import itertools
import os
import platform
import queue
import random
import subprocess
import threading
from collections import Counter
from dataclasses import asdict
from time import perf_counter
from pathlib import Path

from compression import BudgetIndex, warmup
from profile_old import OLD, ROOT, core, load, save, sha
from prepare_inputs import stress
from solver import Instance
import psutil

EXP = ROOT / "experiments"
METHODS = ("old_dense", "route_milp", "frontier_milp", "dense_parent32",
           "dense_packed", "sparse_split", "sparse_packed", "approx_01", "approx_05")
LIMIT = 0.6
MAX_OLD_ARRAY_BYTES = 512 * 2**20
REPEATS = 3

import importlib.util

old_spec = importlib.util.spec_from_file_location("prior_benchmark", OLD/"benchmark.py")
old = importlib.util.module_from_spec(old_spec)
old_spec.loader.exec_module(old)
old.LIMIT = LIMIT


def note(message):
    print(message, flush=True)
    with (ROOT/"PROGRESS.md").open("a", encoding="utf-8") as f:
        f.write("\n- "+message+"\n")


def input_path(label):
    return EXP / f"input_{label}.json"


def query_path(label):
    return EXP / f"queries_{label}.json"


def make_plan():
    all_cases = []
    for c in load(OLD/"protocol.json")["cases"]:
        label = c["label"]
        inst = load(OLD/"experiments"/f"input_{label}.json")
        all_cases.append((label, inst, c["envelope"], c["queries"], False))
    for zones, seed in [(40, 710), (80, 911)]:
        label = f"stress{zones}_seed{seed}"
        inst = stress(size=6, seed=seed, clusters=zones)
        rng = random.Random(seed + 5000)
        inst.costs = {e: rng.randint(8, 16) for e in sorted(inst.contacts)}
        inst.weights = {p: w*100 + rng.randrange(100) for p,w in sorted(inst.weights.items())}
        reference = sum(min(inst.cost(p, r) for r in routes) for p,routes in inst.routes.items())
        n = len(inst.routes)
        queries = list(itertools.product(
            [n*p//100 for p in (25,35,45,55,65,75,85,100)],
            [reference*p//100 for p in (30,45,60,75,90,100,110,120)]))
        rng.shuffle(queries)
        queries[-1] = (n*10, reference*12)  # Saturated query also probes clamping.
        selected = queries[:31]+queries[-1:]
        all_cases.append((label, asdict(inst), list(selected[-1]), selected, True))
    files = []
    for label, inst, envelope, queries, pressure in all_cases:
        assert len(queries) == len(set(map(tuple, queries))) == 32
        assert all(k <= envelope[0] and b <= envelope[1] for k,b in queries)
        for path,obj in [(input_path(label), inst), (query_path(label), queries)]:
            if path.exists():
                assert load(path) == load_roundtrip(obj)
            else:
                save(path,obj)
        files.append(dict(label=label, envelope=envelope, n=len(inst["routes"]), pressure=pressure,
                          options=sum(map(len,inst["routes"].values())), components=inst["meta"]["component_size"],
                          input_sha256=sha(input_path(label)), queries_sha256=sha(query_path(label))))
    return dict(cases=files, methods=METHODS, repeats=REPEATS, threads=1, point_limit=LIMIT,
                guard_seconds=8, old_memory_guard=MAX_OLD_ARRAY_BYTES,
                sparse_candidate_guard=2_000_000, dense_cells_guard=12_000_000,
                epsilons=[.01,.05], seeds=[710,911],
                rss="parent polls isolated worker at nominal 2ms; worker snapshots retained RSS after construction",
                gates=dict(exact_original_points=192, allowed_inexact_or_invalid=0, first_question_gain=1.25,
                           retained_structure_reduction=2.0, approx_must_beat_sparse_exact=True),
                versions=dict(python=platform.python_version(), numpy=core.np.__version__, psutil=psutil.__version__),
                source_hashes={p.name:sha(p) for p in [Path(__file__), ROOT/"profile_old.py", ROOT/"compression.py",
                    ROOT/"test_compression.py", OLD/"benchmark.py", OLD/"protocol.json",
                    ROOT.parent/"v10_pilot/pilot_core.py", ROOT.parent/"v7/experiments/solver.py",
                    ROOT.parent/"v7/experiments/prepare_inputs.py", OLD/"压缩算法发现规约.md"]})


def load_roundtrip(obj):
    import json
    return json.loads(json.dumps(obj))


def independent(inst, result, k, b):
    used = Counter()
    spent = value = 0
    assignment = result["assignment"]
    for p,r in assignment.items():
        assert tuple(r) in inst.routes[p]
        assert all(inst.contacts[x]["v"] == inst.contacts[y]["u"] and inst.contacts[x]["t"] < inst.contacts[y]["t"]
                   for x,y in zip(r,r[1:]))
        assert inst.contacts[r[0]]["t"] >= inst.meta["recovery_epoch"]
        used.update(r)
        spent += sum(inst.costs[e] if inst.costs else 1 for e in r)
        value += inst.weights[p]
    assert (len(assignment),spent,value) == (result["K"],result["B"],result["value"])
    assert len(assignment) <= k and spent <= b and all(q <= inst.rho[e] for e,q in used.items())
    assert not result.get("optimal") or result.get("dual_bound") is None or abs(result["dual_bound"]-value)<1e-4


def get_inst(label):
    d = load(input_path(label))
    d["routes"] = {p:tuple(map(tuple,rs)) for p,rs in d["routes"].items()}
    return Instance(**d)


def exact_fronts(inst,k,b):
    groups = core.decomposition(inst)
    return [core.exact_frontier(inst,c,min(k,len(c)),
                               min(b,sum(max(inst.cost(p,r) for r in inst.routes[p]) for p in c)))[0] for c in groups]


def enumerate_check(plan):
    for case in plan["cases"]:
        label = case["label"]
        dest = EXP/f"enumeration_{label}.json"
        if dest.exists():
            continue
        inst = get_inst(label)
        kk,bb = case["envelope"]
        checks = 0
        for c,front in zip(core.decomposition(inst),exact_fronts(inst, kk,bb)):
            triples = set()
            for selected in itertools.product(*[((),*inst.routes[p]) for p in c]):
                checks += 1
                z = Counter(e for r in selected for e in r)
                k = sum(bool(r) for r in selected)
                b = sum(q * (inst.costs[e] if inst.costs else 1) for e,q in z.items())
                if k<=kk and b<=bb and all(q<=inst.rho[e] for e,q in z.items()):
                    triples.add((k,b,sum(inst.weights[p] for p,r in zip(c,selected) if r)))
            expected = {(k,b,v) for k,b,v in triples
                        if not any(kk2<=k and bb2<=b and vv>=v and (kk2,bb2,vv)!=(k,b,v) for kk2,bb2,vv in triples)}
            assert expected == {o[:3] for o in front}
        save(dest,dict(local_choices=checks,blocks=len(core.decomposition(inst))))
    note("Independent local enumeration passed on all frozen cases.")


def worker(label, method, repeat, k, b):
    inst = get_inst(label)
    dest = EXP/f"run_{label}_{method}_{repeat}.json"
    result = dict(method=method, repeat=repeat, status="complete", loss_budget=0, queries=[])
    if method.startswith(("dense_", "sparse_", "approx_")):
        warmup()
    gc.collect()
    proc = psutil.Process()
    print("READY",flush=True)
    assert input()=="GO"
    t = perf_counter()
    try:
        if method == "old_dense":
            result["structure_bytes_projected"] = (len(core.decomposition(inst))+2)*(k+1)*(b+1)*4
            if result["structure_bytes_projected"] > MAX_OLD_ARRAY_BYTES:
                raise MemoryError("old preflight raw-envelope retained-array guard")
            surface, diag = core.response_surface(inst,k,b)
            result["structure_bytes"] = diag["value_and_parent_bytes"]
            solve = lambda kk,bb: core.surface_query(inst,surface,kk,bb)
        elif method == "route_milp":
            model = core.ReusableMILP(inst)
            solve = lambda kk,bb: model.solve(kk,bb,limit=LIMIT)
        elif method == "frontier_milp":
            model = old.FrontierMILP(inst,k,b)
            solve = model.solve
        else:
            approximate = method.startswith("approx_")
            fronts = exact_fronts(inst,k,b)
            index = BudgetIndex(fronts,k,b,"approx" if approximate else method,
                                epsilon_percent=int(method[-2:]) if approximate else 1)
            def solve(kk,bb):
                value,assignment = index.query(kk,bb)
                ans = core.checked(inst,assignment,kk,bb)
                assert ans["value"] == value
                return ans
            result.update(structure_bytes=index.array_bytes, upper_bound=index.upper_bound,
                          loss_budget=index.loss_budget, layers=index.layer_sizes,
                          candidates_generated=getattr(index,"candidates_generated",None),
                          effective_envelope=[index.kmax,index.bmax])
        result["precompute_ms"] = (perf_counter()-t)*1000
        result["retained_rss_bytes"] = proc.memory_info().rss
        if method.endswith("_milp"):
            lp = model.h.getLp()
            matrix = lp.a_matrix_
            # Logical CSR/CSC vector accounting, not native allocation.
            result["structure_bytes"] = (8*(3*lp.num_col_+2*lp.num_row_+len(matrix.value_))
                                         +4*(len(matrix.index_)+len(matrix.start_)))
        # No query file or point is passed to any constructor. Read only here.
        queries = load(query_path(label))
        elapsed = result["precompute_ms"]
        for kk,bb in queries:
            q0 = perf_counter()
            ans = solve(kk,bb)
            ans.setdefault("optimal", not method.startswith("approx_"))
            independent(inst,ans,kk,bb)
            qms = (perf_counter()-q0)*1000
            elapsed += qms
            result["queries"].append(dict(K=kk,B=bb,solution=ans,cumulative_ms=elapsed,query_ms=qms))
    except (core.Guard,MemoryError,TimeoutError) as exc:
        result.update(status="guard",reason=str(exc),guard_ms=(perf_counter()-t)*1000)
    print("DONE",flush=True)
    assert input()=="SAVE"
    save(dest,result)


def isolated(case, method, repeat):
    label = case["label"]
    dest = EXP / f"run_{label}_{method}_{repeat}.json"
    if dest.exists() and "peak_rss_bytes" in load(dest):
        return
    args = [sys.executable, str(Path(__file__)), "worker", label,method,str(repeat),*map(str,case["envelope"])]
    with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True, bufsize=1, env={**os.environ,"PYTHONUTF8":"1"}) as sub:
        events = queue.Queue()
        def read():
            for line in sub.stdout:
                events.put(line.strip())
            events.put(None)
        threading.Thread(target=read,daemon=True).start()
        log = []
        try:
            def await_event(name, timeout):
                deadline = perf_counter()+timeout
                while perf_counter()<deadline:
                    line = events.get(timeout=max(.001,deadline-perf_counter()))
                    if line is None:
                        raise RuntimeError("worker quit")
                    if line == name:
                        return
                    log.append(line)
                raise TimeoutError(name)
            await_event("READY",90)
            proc = psutil.Process(sub.pid)
            start = proc.memory_info().rss
            peak, samples = start, 1
            sub.stdin.write("GO\n")
            sub.stdin.flush()
            deadline = perf_counter()+75
            while perf_counter()<deadline:
                try:
                    line = events.get(timeout=.002)
                    if line == "DONE":
                        peak = max(peak,proc.memory_info().rss)
                        break
                    if line is None:
                        raise RuntimeError("worker quit")
                    log.append(line)
                except queue.Empty:
                    pass
                peak = max(peak,proc.memory_info().rss)
                samples += 1
            else:
                raise TimeoutError("worker hard limit 75s")
            sub.stdin.write("SAVE\n")
            sub.stdin.flush()
            assert sub.wait(timeout=15)==0
            result = load(dest)
            result.update(peak_rss_bytes=peak, starting_rss_bytes=start, rss_samples=samples)
            save(dest,result)
        except Exception as exc:
            if sub.poll() is None:
                sub.kill()
            sub.wait(timeout=10)
            while not events.empty():
                log.append(events.get())
            save(dest,dict(status="error",method=method,repeat=repeat,reason=str(exc),log=log,
                           queries=[],peak_rss_bytes=locals().get("peak"),starting_rss_bytes=locals().get("start")))
            print(label, method, repeat, str(exc),log[-8:], flush=True)


def main():
    plan = make_plan()
    path = ROOT/"protocol_compression.json"
    if path.exists():
        assert load(path)==load_roundtrip(plan), "protocol or inputs changed"
    else:
        save(path,plan)
        note("Frozen compression protocol written before formal timing.")
    enumerate_check(plan)
    for i,case in enumerate(plan["cases"]):
        for rep in range(REPEATS):
            start = (i+rep) % len(METHODS)
            for method in METHODS[start:]+METHODS[:start]:
                isolated(case,method,rep)
            note(f"{case['label']}: repetition {rep+1} saved.")


if __name__ == "__main__":
    if len(sys.argv)>1:
        _, _, label, method, rep, k, b = sys.argv
        worker(label,method,int(rep),int(k),int(b))
    else:
        main()
