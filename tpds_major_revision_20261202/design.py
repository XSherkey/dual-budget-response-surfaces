from bootstrap import ROOT,OUT,PREVIOUS,V25,prior,core
from edge_data import synthesize,workloads
from affinity import core_groups
from pathlib import Path
from random import Random
from math import hypot
import json

LEGACY=ROOT.parent/"compression_v2_20261201/experiments_v2"
R2=ROOT.parent/"tpds_r2_20261201"
CASES={"regions":"regions40_seed710","stress40":"stress40_seed710","stress80":"stress80_seed911",
       "ultra":"ultra80_seed1301","corr40":"edge40_corr_A","corr":"edge120_corr_A","hetero":"edge120_hetero_A"}
HARD=R2/"experiments_tpds_r2"

def orderings(qs,seed):
    rows={}
    cols={}
    for k,b in sorted(map(tuple,qs)):
        rows.setdefault(k,[]).append((k,b))
        cols.setdefault(b,[]).append((k,b))
    serp=lambda g:[q for i,row in enumerate(g.values()) for q in (row if i%2==0 else row[::-1])]
    points=sorted(map(tuple,qs))
    random=points.copy()
    Random(seed).shuffle(random)
    # Farthest remaining relative to the previous point on normalized axes.
    jumps=[points[0]]
    remaining=points[1:]
    dk=max(rows)-min(rows) or 1
    db=max(cols)-min(cols) or 1
    while remaining:
        a,b=jumps[-1]
        i=max(range(len(remaining)),key=lambda i:((remaining[i][0]-a)/dk)**2+((remaining[i][1]-b)/db)**2)
        jumps.append(remaining.pop(i))
    return dict(row=serp(rows),column=serp(cols),monotone=points[::-1],random=random,jump=jumps)


def design(write):
    final=prior.load(PREVIOUS/"protocol_final.json")
    protocols=[prior.load(V25/f"protocol_{s}.json") for s in ("repair","systems")]
    systems={c["label"]:c["envelope"] for p in protocols for c in p["cases"]}
    old={c["label"]:c["envelope"] for c in prior.load(LEGACY/"summary_v2.json")["cases"]}
    hard=prior.load(R2/"protocol_tpds_r2.json")
    datasets={}
    arrays={}
    def add(key,data,env,qs):
        path=OUT/f"input_{key}.json"
        write(path,data,True)
        datasets[key]={"path":path.name,"sha":prior.sha(path),"env":env,"gang":data.get("kind")=="gang"}
        arrays[key]=qs
    for key,label in CASES.items():
        parent=LEGACY if label in old else V25/"experiments_tpds"
        env=(old if label in old else systems)[label]
        add(key,prior.load(parent/f"input_{label}.json"),env,prior.load(parent/f"queries_{label}.json")[:32])
    for key,label in (("weak","edge40_hetero"),("new_hetero","edge120_hetero"),("new_corr","edge120_corr")):
        seed={"weak":26831,"new_hetero":26833,"new_corr":26849}[key]
        data=synthesize(40 if key=="weak" else 120,seed,key=="new_corr",
                        prior.load(V25/"sources/calibration.json"),prior.Instance)
        env,qs=workloads(data,seed+67)
        add(key,data,env,qs["A"][:32])
    for m in (40,80,120):
        label=f"edge_nonconvex_hard{m}"
        data=prior.load(HARD/f"input_{label}.json")
        qs=prior.load(HARD/f"queries_C_{label}.json")
        add(f"gang{m}",data,hard["instances"][label]["envelope"],qs)
    # Independent perturbations cover envelope, value span, and option count.
    base=prior.load(OUT/"input_corr40.json")
    k,b=datasets["corr40"]["env"]
    for key,env,scale,thin in (("smaller_K",[k//2,b],1,False),("smaller_B",[k,b//2],1,False),
                               ("larger_U",[k,b],3,False),("smaller_f",[k,b],1,True)):
        data=json.loads(json.dumps(base))
        data["weights"]={job:scale*v for job,v in data["weights"].items()}
        if thin:
            data["routes"]={job:r[:1] for job,r in data["routes"].items()}
        qs=[(min(a,env[0]),min(c,env[1])) for a,c in arrays["corr40"]]
        add(key,data,env,qs)
    for key,capacity,overlap in (("gang_small",.65,1.),("gang_overlap",1.,.45),("gang_joint",.65,.45)):
        data=prior.load(OUT/"input_gang80.json")
        for i,g in enumerate(data["groups"][:6]):
            for mode in g["modes"]:
                # Offset the two families toward a common resource ratio.
                mid=1.6*mode["slots"]
                mode["cost"]=max(1,round(capacity*(mid+(mode["cost"]-mid)*overlap)))
                mode["utility"]=max(1,round(capacity*mode["utility"]))
                mode["slots"]=max(1,round(capacity*mode["slots"]))
                mode["members"]=mode["members"][:mode["slots"]]
            g["capacity"]=max(x["slots"] for x in g["modes"])
        add(key,data,datasets["gang80"]["env"],arrays["gang80"])
    jobs=[]
    hashes={}
    def batch(stage,key,p,methods,queries,**more):
        path=OUT/f"queries_{stage}_{key}.json"
        write(path,queries,True)
        hashes[path.name]=prior.sha(path)
        for rep in range(5):
            for method in methods[rep%len(methods):]+methods[:rep%len(methods)]:
                key_id=f"{stage}_{key}_{method}_{p}_{rep}"
                jobs.append(dict(key=key_id,stage=stage,label=key,p=p,method=method,rep=rep,query=path.name,**more))
    for key in ("regions","stress40","stress80","ultra"):
        batch("legacy",key,1,["naive","window","checkpoint","sparse","index","dual_warm","path60","col60"],arrays[key])
    for key in ("regions","corr40","corr"):
        batch("dense",key,6,["naive","crop","pack","window"],arrays[key])
    for key in ("corr40","corr","ultra","weak"):
        batch("interval",key,6,["point","index","sparse"],arrays[key])
    for key in ("ultra","corr"):
        batch("topology",key,6,["balanced","chain","b1","b2","b4","b8","r1","r3","r4"],arrays[key])
    for key in ("stress80","ultra","hetero","corr"):
        for p in (1,2,4,6,12):
            batch("scale",key,p,["index","dual_warm","mmkp","path60","col60"]+(
                ["static","lpt"] if p==6 else []),arrays[key])
    for key in ("corr40","smaller_K","smaller_B","larger_U","smaller_f"):
        batch("size",key,6,["index"],arrays[key])
    for key in ("ultra","hetero","corr","new_hetero","new_corr"):
        if key in ("ultra","hetero","corr"):
            label=CASES[key]
            qs=prior.load(PREVIOUS/"experiments_tpds_final"/f"queries_C_{label}.json")
        else:
            k,b=datasets[key]["env"]
            qs=[(round(k*(.26+.63*i/31)),round(b*(.27+.64*j/31))) for i in range(32) for j in range(32)]
        assert len(set(map(tuple,qs)))==1024
        batch("order",key,6,["index","window","dual_warm"],orderings(qs,4201),rotate_orders=True)
        if key in ("hetero","corr"):
            batch("limits",key,6,["path60","path200","path500","col60","col200","col500","reference"],
                  sorted(qs)[::64])
        if key=="ultra":
            batch("bounds",key,6,["lp"],sorted(qs))
    for key in ("gang40","gang80","gang120","gang_small","gang_overlap","gang_joint"):
        methods=["lp","window","index","dual_cold","dual_warm","mmkp","greedy"]
        if key in ("gang40","gang80","gang120"):
            methods+=["path60","col60","one","lp_path"]
        batch("gang",key,6,methods,arrays[key])
    return dict(datasets=datasets,queries=hashes,jobs=jobs,cores=core_groups(),
                repeats=5,thread_policy="process affinity, physical siblings last",solver=core.highspy.Highs().version(),
                duration_guard_s=60,isolated_wall_guard_s=300,rss_poll_s=.005)

