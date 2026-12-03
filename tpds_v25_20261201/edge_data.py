"""Extract trace marginals and create synthetic pinned-cluster schedules."""
import csv
import hashlib
import io
import math
from pathlib import Path
from random import Random
import tarfile
from dataclasses import asdict

ROOT=Path(__file__).resolve().parent
SHA="cd1d6dc3215d2a8607ccf6b6dd952b5db776df86926c73259fea7c1499ac40e5"


def calibrate(save, load):
    archive=ROOT/"sources"/"pai_task_table.tar.gz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==SHA
    cached=ROOT/"sources"/"calibration.json"
    if cached.exists():
        data=load(cached)
        assert data["archive_sha256"]==SHA
        return data
    header=(ROOT/"sources"/"pai_task_table.header").read_text(encoding="utf8").strip().split(",")
    rng=Random(13017)
    population=0
    sample=[]
    with tarfile.open(archive, "r:gz") as tar:
        with io.TextIOWrapper(tar.extractfile("pai_task_table.csv"),encoding="utf8") as data:
            for r in csv.DictReader(data,fieldnames=header):
                if r["status"]!="Terminated":
                    continue
                try:
                    gpu=float(r["plan_gpu"])
                    seconds=float(r["end_time"])-float(r["start_time"])
                except (ValueError,TypeError):
                    continue
                if not (math.isfinite(gpu) and math.isfinite(seconds) and gpu>0 and seconds>0):
                    continue
                population+=1
                p=(gpu,seconds)
                if len(sample)<4096:
                    sample.append(p)
                else:
                    j=rng.randrange(population)
                    if j<len(sample):
                        sample[j]=p
    def q(col,frac):
        ordered=sorted(x[col] for x in sample)
        return ordered[round((len(ordered)-1)*frac)]
    result=dict(archive_sha256=SHA,population=population,sample=sample,reservoir_seed=13017,
                source_url="https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020",
                policy="Terminated GPU-requesting task rows with finite positive elapsed times",
                quantiles={str(f):[q(0,f),q(1,f)] for f in (.1,.25,.5,.75,.9,.99)})
    save(cached,result)
    return result


def synthesize(groups, seed, correlated, data, instance):
    rng=Random(seed)
    routes, weights, caps, contacts, costs, old = {}, {}, {}, {}, {}, {}
    jobs=10 if groups in (16,80) else 12
    load_meta=dict(source_sha256=SHA, clusters=groups, tasks_per_cluster=jobs, correlated=correlated,
                   windows=4, local_capacity=[2,2,2,1], recovery_epoch=0, empirical_rows=[])
    def contact(key,u,v,t,cap,price):
        contacts[key]=dict(u=u,v=v,t=t,capacity=cap)
        caps[key],costs[key]=cap,price
        return key
    for i in range(groups):
        region=f"c{i:03d}"
        slots=[contact(f"{region}:slot:{j}",region,f"{region}:gpu:{j}",2*j,cap,0)
               for j,cap in enumerate(load_meta["local_capacity"])]
        for j in range(jobs):
            job=f"{region}:job:{j:02d}"
            index=rng.randrange(len(data["sample"]))
            gpu,seconds=data["sample"][index]
            load_meta["empirical_rows"].append(index)
            gpu_bin=max(1,min(16,round(gpu/25)))
            time_bin=max(1,min(16,round(math.log2(1+seconds/60))))
            base=4+gpu_bin+time_bin+gpu_bin*time_bin//3+rng.randint(0,5)
            weights[job]=base+10 if correlated else rng.randint(10,40)*rng.choice((1,1,2,8))
            first=(j+i)%4
            opts=[]
            for rank,s in enumerate((first,(first+1+rng.randrange(3))%4)):
                tail=contact(f"{job}:config:{rank}",f"{region}:gpu:{s}",f"{job}:done",2*s+1,1,base+rank*3)
                opts.append((slots[s],tail))
            routes[job]=tuple(opts)
            old[job]=()
    label=f"edge{groups}_{'corr' if correlated else 'hetero'}"
    return asdict(instance(label,routes,weights,caps,old,contacts,load_meta,costs))


def workloads(inst, seed):
    rng=Random(seed)
    n=len(inst["routes"])
    cost=sum(min(sum(inst["costs"][e] for e in r) for r in rs) for rs in inst["routes"].values())
    kmax=round(.62*n)
    bmax=round(.66*cost)
    # The two workloads have the same envelope and fixed task snapshot.
    timed=[]
    for t in range(128):
        phi=2*math.pi*t/64
        k=round(n*(.39+.17*math.sin(phi))+rng.uniform(-.012,.012)*n)
        b=round(cost*(.39+.20*math.cos(phi+.55))+rng.uniform(-.012,.012)*cost)
        timed.append((k,b))
    grid=[(round(n*k/100),round(cost*b/100)) for k in (21,26,31,36,41,46,51,56)
          for b in (18,24,30,36,42,48,54,60)]
    return (kmax,bmax), {"A":timed,"B":grid}
