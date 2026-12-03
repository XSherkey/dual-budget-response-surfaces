"""Freeze a chronological PAI cohort and synthetic budget streams."""
from collections import Counter
import csv
import hashlib
import io
import math
from random import Random
import tarfile

STEP = 300
EPOCHS = 12


def replay(path):
    header = "job_name task_name inst_num status start_time end_time plan_cpu plan_mem plan_gpu gpu_type".split()
    events = Counter()
    rows = []
    with tarfile.open(path) as tar:
        source = io.TextIOWrapper(tar.extractfile("pai_task_table.csv"), encoding="utf8")
        for number, row in enumerate(csv.DictReader(source, fieldnames=header)):
            if row["status"] != "Terminated":
                continue
            try:
                start,end,gpu = (float(row[n]) for n in ("start_time","end_time","plan_gpu"))
            except (ValueError,TypeError):
                continue
            if not all(map(math.isfinite,(start,end,gpu))) or end<=start or gpu<=0:
                continue
            events[int(start)//STEP] += 1
            events[int(end)//STEP] += 1
            rows.append((start,end,gpu,number))
    first=min(events)+EPOCHS
    last=max(events)-EPOCHS
    start=max(range(first,last),key=lambda t:sum(events[j] for j in range(t,t+EPOCHS)))
    rows=[r for r in rows if r[0] <= (start+EPOCHS-1)*STEP and r[1] > start*STEP]
    ranked=sorted(rows,key=lambda r:hashlib.sha256(str(r[3]).encode()).digest())
    previous=set()
    for i in range(EPOCHS):
        t=(start+i)*STEP
        active=[r for r in ranked if r[0]<=t<r[1]]
        buckets={}
        for r in active:
            group=int.from_bytes(hashlib.sha256(f"placement:{r[3]}".encode()).digest()[:4],"little")%16
            bucket=buckets.setdefault(group,[])
            if len(bucket)<6:
                bucket.append(r)
        routes,weights,rho,old,contacts,costs={}, {}, {}, {}, {}, {}
        selected=set()
        for group,bucket in buckets.items():
            for gpu_class in range(5):
                for tier in range(2):
                    edge=f"c{group}:{gpu_class}:{tier}"
                    contacts[edge]=dict(u=f"c{group}",v=edge,t=0,capacity=2)
                    rho[edge]=2
                    costs[edge]=0
            for a,z,gpu,n in bucket:
                selected.add(n)
                job=f"task{n}"
                gpu_class=max(0,min(4,math.ceil(gpu/100)-1))
                price=max(1,math.ceil((gpu/100)*(z-a)/3600))
                weights[job]=1+math.ceil(gpu/100)
                old[job]=()
                choices=[]
                for tier in range(2):
                    edge=f"c{group}:{gpu_class}:{tier}"
                    tail=f"{job}:{tier}"
                    contacts[tail]=dict(u=edge,v=job,t=1,capacity=1)
                    rho[tail]=1
                    costs[tail]=price+tier
                    choices.append((edge,tail))
                routes[job]=choices
        label=f"pai{i+1:02d}"
        # Use the reachable cost range with both placement options included.
        K=len(selected)
        B=sum(max(sum(costs[e] for e in route) for route in rs) for rs in routes.values())
        instance=dict(label=label,routes=routes,weights=weights,rho=rho,old=old,
                      contacts=contacts,meta=dict(recovery_epoch=0),costs=costs)
        info=dict(epoch=i+1,time=t,trace_events=events[t//STEP],active=len(active),
                  selected=K,cohort_changes=len(previous^selected))
        previous=selected
        yield label,instance,(K,B),info


def queries(K,B,seed):
    rng=Random(seed)
    centers=[(round(K*rng.uniform(.22,.78)),round(B*rng.uniform(.22,.78))) for _ in range(24)]
    weights=[1/(i+1)**1.25 for i in range(len(centers))]
    base=centers[0]
    return {
        "zipf":rng.choices(centers,weights,k=1024),
        "repeat":[centers[(j//8)%8] for j in range(1024)],
        "local":[(min(K,round(base[0]*rng.uniform(.9,1.1))),
                  min(B,round(base[1]*rng.uniform(.9,1.1)))) for _ in range(1024)],
        "monotone":sorted((round(K*(.1+.8*i/31)),round(B*(.1+.8*j/31)))
                          for i in range(32) for j in range(32))
    }
