"""Read the prior inputs, measure original and instrumented dense surfaces."""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "localized_repeated_queries_20261201"
sys.path.insert(0, str(ROOT.parent / "v10_pilot"))
import pilot_core as core
import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def density(grid):
    prefix = np.maximum.accumulate(np.maximum.accumulate(grid, axis=0), axis=1)
    lower = np.full_like(grid, -10**8)
    lower[1:] = prefix[:-1]
    np.maximum(lower[:, 1:], prefix[:, :-1], out=lower[:, 1:])
    reachable = grid >= 0
    skyline = np.count_nonzero(reachable & (grid > lower))
    count = np.count_nonzero(reachable)
    return dict(cells=grid.size, reachable=int(count), skyline=int(skyline), dominated=int(count-skyline))


def instrument(inst, k, b, trace=False):
    t = perf_counter()
    fronts = [core.exact_frontier(inst, comp, k, b)[0] for comp in core.decomposition(inst)]
    local = perf_counter() - t
    parents = []
    dp = np.full((k+1, b+1), -10**8, dtype=np.int32)
    dp[0, 0] = 0
    parent_time = work_time = 0
    stages = []
    for front in fronts:
        t = perf_counter()
        nxt = np.full_like(dp, -10**8)
        work_time += perf_counter()-t
        t = perf_counter()
        parent = np.full(dp.shape, -1, dtype=np.int32)
        parent_time += perf_counter()-t
        for idx, (ki, bi, vi, _) in enumerate(front):
            t = perf_counter()
            old = dp[:k+1-ki, :b+1-bi]
            target = nxt[ki:, bi:]
            cand = old + vi
            mask = (old >= 0) & (cand > target)
            target[mask] = cand[mask]
            work_time += perf_counter()-t
            t = perf_counter()
            parent[ki:, bi:][mask] = idx
            parent_time += perf_counter()-t
        if trace:
            stages.append(density(nxt))
        t = perf_counter()
        dp = nxt
        parents.append(parent)
        work_time += perf_counter()-t
    t = perf_counter()
    vals = dp.copy()
    cell = np.arange(dp.size, dtype=np.int32).reshape(dp.shape)
    for i in range(1, k+1):
        mask = vals[i-1] > vals[i]
        vals[i, mask] = vals[i-1, mask]
        cell[i, mask] = cell[i-1, mask]
    for j in range(1, b+1):
        mask = vals[:, j-1] > vals[:, j]
        vals[mask, j] = vals[mask, j-1]
        cell[mask, j] = cell[mask, j-1]
    lookup = perf_counter()-t
    return (vals, cell, parents), dict(local_ms=local*1000, convolution_ms=work_time*1000,
                parents_ms=parent_time*1000, prefix_ms=lookup*1000,
                lookup_bytes=vals.nbytes+cell.nbytes, parent_bytes=sum(p.nbytes for p in parents),
                stages=stages)


def main():
    old_plan = load(OLD / "protocol.json")
    specs = []
    for c in old_plan["cases"]:
        path = OLD / "experiments" / f"input_{c['label']}.json"
        specs.append(dict(**c, path=str(path.relative_to(ROOT.parent)), sha256=sha(path)))
    plan = dict(cases=specs, repeats=3, rotation="alternates original and instrumentation",
                threads=1, profile_sha256=sha(Path(__file__)))
    save(ROOT/"profile_protocol.json", plan)
    records = []
    for c in specs:
        inst = core.restore(load(ROOT.parent/c["path"]))
        # Original inputs use hop cost. PilotInstance uses 4+3h.
        from solver import Instance
        inst = Instance(inst.label, inst.routes, inst.weights, inst.rho, inst.old, inst.contacts, inst.meta)
        unmodified = []
        measured = []
        for repeat in range(3):
            for method in (("original", "traced") if repeat%2==0 else ("traced", "original")):
                if method == "original":
                    surface, original = core.response_surface(inst, *c["envelope"])
                    unmodified.append(original)
                    values = surface[0].copy()
                    del surface
                else:
                    reconstructed, row = instrument(inst, *c["envelope"])
                    measured.append(row)
                    measured_values = reconstructed[0].copy()
                    del reconstructed
            assert np.array_equal(values, measured_values)
        parts, trace = instrument(inst, *c["envelope"], trace=True)
        assert np.array_equal(values, parts[0])
        record = dict(label=c["label"], regions=c["regions"], envelope=c["envelope"],
            original_ms=median(r["precompute_ms"] for r in unmodified), repeats=measured,
            medians={k:median(r[k] for r in measured) for k in ("local_ms","convolution_ms","parents_ms","prefix_ms")},
            lookup_bytes=trace["lookup_bytes"], parent_bytes=trace["parent_bytes"], stages=trace["stages"])
        records.append(record)
        save(ROOT/"experiments/profile.json", records)
        print(c["label"], record["medians"], trace["stages"][-1], flush=True)
    with (ROOT/"PROGRESS.md").open("a",encoding="utf-8") as f:
        f.write("\n- 阶段 0 六个输入均完成，原实现与插桩版本整表逐格一致。结果保存在 experiments/profile.json。\n")


if __name__ == "__main__":
    main()
