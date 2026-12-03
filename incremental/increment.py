"""Run only the frozen supplemental jobs through the cloud worker."""
from collections import Counter
from hashlib import sha256
import itertools
import os
from pathlib import Path
import sys

BASE=Path(os.environ.get("TPDS_BASE","/root/tpds_cloud_bench/full/tpds_major_revision_20261202"))
HERE=Path(__file__).resolve().parent
OUT=HERE/"records"
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(BASE))
import run_revision as runner
from affinity import core_groups
from trace_replay import replay, queries

prior=runner.prior
base_load=prior.load
base_make=runner.make
base_warm=runner.warm
protocol_path=HERE/"protocol.json"


class Memo:
    def __init__(self, frontiers, threads):
        self.model=runner.ParallelSearch(frontiers,"dual_warm",threads)
        self.cache={}

    @property
    def prices(self):
        return self.model.prices

    @prices.setter
    def prices(self,value):
        self.cache.clear()
        self.model.prices=value

    def query(self,k,b):
        key=k,b
        hit=key in self.cache
        if not hit:
            self.cache[key]=self.model.query(k,b)
        value,assignment,info=self.cache[key]
        return value,assignment,{**info,"memo_hit":hit}


def make(job,instance,fronts,k,b):
    method=job["method"]
    p=job["p"]
    if job.get("memo"):
        return Memo(fronts,p)
    if method=="sort" or method.startswith("eps") or job["stage"]=="coverage":
        ppm=job.get("ppm",50000)
        if max(sum(max(f[x][i] for x in range(len(f))) for f in fronts) for i in (0,1,2))>=2**31:
            raise MemoryError("signed 32-bit coordinate/utility guard")
        return runner.ParallelIndex(fronts,k,b,ppm,2 if job["label"]=="corr" else 4,p,
                                    runs=method!="point",lpt=method!="sort",profile=True)
    return base_make(job,instance,fronts,k,b)


def warm(job):
    if job.get("memo"):
        base_warm({**job,"memo":False})
    elif job["method"]=="sort" or job["method"].startswith("eps"):
        base_warm({**job,"method":"index"})
    else:
        base_warm(job)


def grid(k,b):
    return [(round(k*(.1+.8*i/31)),round(b*(.1+.8*j/31)))
            for i in range(32) for j in (range(32) if i%2==0 else range(31,-1,-1))]


def freeze():
    baseline=base_load(BASE/"protocol_revision.json")
    for file,digest in baseline["sources"].items():
        assert prior.sha(BASE/file)==digest,file
    assert len(core_groups())==32 and sum(map(len,core_groups()))==64
    ds={}
    jobs=[]
    qhash={}
    trace=[]

    def dataset(label,instance=None,env=None):
        if instance is None:
            spec=baseline["datasets"][label]
            source=BASE/"experiments"/spec["path"]
            assert prior.sha(source)==spec["sha"]
            dest=OUT/spec["path"]
            if not dest.exists():
                os.link(source,dest)
            ds[label]=spec
        else:
            path=OUT/f"input_{label}.json"
            runner.write(path,instance,True)
            ds[label]={"path":path.name,"sha":prior.sha(path),"env":env,"gang":False}

    def batch(stage,label,p,methods,points):
        path=OUT/f"queries_{stage}_{label}.json"
        runner.write(path,points,True)
        qhash[path.name]=prior.sha(path)
        for rep in range(5):
            for tag,params in methods[rep%len(methods):]+methods[:rep%len(methods)]:
                jobs.append(dict(key=f"{stage}_{label}_{tag}_{p}_{rep}",stage=stage,label=label,
                                 p=p,rep=rep,query=path.name,**params))

    def m(names):
        return [(name,dict(method=name)) for name in names]

    for label in ("corr","hetero","ultra","stress80","corr40","larger_U","new_corr","new_hetero"):
        dataset(label)
    for label in ("corr","hetero"):
        points=base_load(BASE/"experiments"/f"queries_scale_{label}.json")
        for p in (1,4,16,32):
            batch("densescale",label,p,m(["window"]),points)
    for label in ("corr","hetero","ultra","stress80"):
        batch("factor",label,32,m(["sort"]),base_load(BASE/"experiments"/f"queries_scale_{label}.json"))
    for label in ("corr40","larger_U"):
        batch("coverage",label,32,m(["point","index"]),base_load(BASE/"experiments"/f"queries_size_{label}.json"))
    for label in ("corr40","corr","hetero","ultra"):
        points=base_load(BASE/"experiments"/f"queries_order_{label}.json")["row"] if label!="corr40" else grid(*ds[label]["env"])
        methods=[(f"eps{ppm}",dict(method=f"eps{ppm}",ppm=ppm)) for ppm in (1000,5000,10000,20000,50000,100000)]
        if label=="corr40":
            methods+=m(["window"])
        batch("epsilon",label,32,methods,points)
    for label in ("new_corr","new_hetero"):
        points=sorted(base_load(BASE/"experiments"/f"queries_order_{label}.json")["row"])
        rng=runner.Random(721 if label=="new_corr" else 723)
        chosen={tuple(points[i]) for i in range(0,1024,32)}
        raw=BASE/"experiments"/f"order_{label}_index_32_0.json.gz"
        index=runner.read_run(raw)["queries"]["row"]
        exact=runner.read_run(BASE/"experiments"/f"order_{label}_window_32_0.json.gz")["queries"]["row"]
        paired=sorted(zip(index,exact),key=lambda z:((z[1]["answer"]["value"]-z[0]["answer"]["value"])/max(1,z[1]["answer"]["value"]),rng.random()),reverse=True)
        for a,b in paired[:16]:
            chosen.add((a["K"],a["B"]))
        batch("certificate",label,32,m(["path10000","reference"]),sorted(chosen))
    archive=HERE/"pai_task_table.tar.gz"
    source_hash=prior.sha(archive)
    assert source_hash=="cd1d6dc3215d2a8607ccf6b6dd952b5db776df86926c73259fea7c1499ac40e5"
    for label,instance,env,info in replay(archive):
        dataset(label,instance,env)
        trace.append(info)
        methods=m(["window","index","dual_warm","mmkp","path60"])+[("memo",dict(method="dual_warm",memo=True))]
        batch("replay",label,32,methods,queries(*env,1000+info["epoch"]))
    plan=dict(datasets=ds,queries=qhash,jobs=jobs,cores=core_groups(),trace=trace,
              source_hash=source_hash,baseline_protocol=prior.sha(BASE/"protocol_revision.json"),
              sources={p.name:prior.sha(p) for p in (Path(__file__),HERE/"trace_replay.py")},
              counts=dict(Counter(j["stage"] for j in jobs)))
    runner.write(protocol_path,plan,True)
    return plan


def main():
    runner.OUT=OUT
    runner.make=make
    runner.warm=warm
    runner.__file__=__file__
    if sys.argv[1:2]==["worker"]:
        prior.load=lambda path: base_load(protocol_path if path==BASE/"protocol_revision.json" else path)
        runner.worker(sys.argv[2])
        return
    with runner.v2.lock("dispatch.lock"):
        plan=freeze()
        print(plan["counts"],flush=True)
        stages=sys.argv[1:]
        if stages==["freeze"]:
            return
        for job in plan["jobs"]:
            if stages and job["stage"] not in stages:
                continue
            runner.isolate(job)
            print(job["key"],flush=True)


if __name__=="__main__":
    main()
