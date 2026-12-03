"""Derive a Linux protocol from the immutable desktop experiment inputs."""
from collections import Counter
from pathlib import Path

from affinity import core_groups
from bootstrap import OUT, ROOT, V25, core, prior
from design import workloads, synthesize
from exact_ablation import BYTE_LIMIT, CELL_LIMIT, BUILD_LIMIT

SCALE = (1, 2, 4, 8, 16, 32, 64)


def design(write):
    desktop = prior.load(ROOT / "desktop_protocol.json")
    groups = core_groups()
    physical = len(groups)
    logical = sum(map(len, groups))
    assert logical >= max(SCALE)
    datasets = desktop["datasets"].copy()
    queries = desktop["queries"].copy()
    jobs = []
    for name, sha in queries.items():
        assert prior.sha(OUT / name) == sha, name
    for label, info in datasets.items():
        assert prior.sha(OUT / info["path"]) == info["sha"], label

    def batch(stage, label, p, methods, query):
        for rep in range(5):
            rotated = rep % len(methods)
            for method in methods[rotated:] + methods[:rotated]:
                jobs.append(dict(stage=stage, label=label, p=p, rep=rep, method=method,
                                 key=f"{stage}_{label}_{method}_{p}_{rep}", query=query))

    for job in desktop["jobs"]:
        if job["stage"] == "scale":
            continue
        p = 1 if job["p"] == 1 else physical
        jobs.append({**job, "p": p,
                     "key": f"{job['stage']}_{job['label']}_{job['method']}_{p}_{job['rep']}"})
    for label in ("stress80", "ultra", "hetero", "corr"):
        query = f"queries_scale_{label}.json"
        for p in SCALE:
            methods = ["index","dual_warm","mmkp","path60","col60"]
            if p == physical:
                methods += ["static","lpt"]
            batch("scale", label, p, methods, query)

    calibration = prior.load(V25 / "sources/calibration.json")
    for label, m, seed, correlated in (
        ("corr16",16,26863,True),("corr80",80,26867,True),
        ("corr160",160,26871,True),("hetero160",160,26879,False),
    ):
        inst = synthesize(m, seed, correlated, calibration, prior.Instance)
        env, qs = workloads(inst, seed + 67)
        inputs = OUT / f"input_{label}.json"
        query = OUT / f"queries_expand_{label}.json"
        write(inputs, inst, True)
        write(query, qs["A"][:32], True)
        datasets[label] = dict(path=inputs.name, sha=prior.sha(inputs), env=env, gang=False,
                               generator_seed=seed, query_seed=seed+67, clusters=m, correlated=correlated)
        queries[query.name] = prior.sha(query)
        batch("expand", label, physical, ["window","index","dual_warm","mmkp","path60","col60"],query.name)

    return dict(datasets=datasets, queries=queries, jobs=jobs, cores=groups, repeats=5,
                thread_policy="NUMA-compact distinct cores before SMT siblings",
                physical_threads=physical, logical_threads=logical, scale_threads=SCALE,
                stage_counts=dict(Counter(job["stage"] for job in jobs)),
                solver=core.highspy.Highs().version(), dense_byte_limit=BYTE_LIMIT,
                dense_cell_limit=CELL_LIMIT, dense_build_limit_s=BUILD_LIMIT,
                rss_poll_s=.005, isolated_wall_guard_s=900,
                desktop_protocol_sha256=prior.sha(ROOT/"desktop_protocol.json"))
