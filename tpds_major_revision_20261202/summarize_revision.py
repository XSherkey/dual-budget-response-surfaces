"""Audit witnesses, align budget-key references and write experiment summaries."""
from run_revision import ROOT,OUT,PREVIOUS,prior,read_run,load_instance,write,core
from workloads import check_gang
from collections import Counter,defaultdict
from itertools import groupby
from math import isfinite,floor
from pathlib import Path
import numpy as np


def distribution(xs):
    if not len(xs):
        return None
    a=np.asarray(xs,float)
    return dict(median=float(np.median(a)),q1=float(np.percentile(a,25)),
                q3=float(np.percentile(a,75)),n=len(a))


def tails(xs):
    return np.percentile(xs,[50,95,99]).tolist() if len(xs) else None


def cross(a,b):
    for i in range(len(a)-1,-1,-1):
        if a[i]>=b[i]:
            return i+2 if i+1<len(a) else None
    return 1


def gap(top,v):
    return 100*(top-v)/top if top else 0.


def update_bound(lookup,key,bound):
    if bound is not None and isfinite(bound):
        lookup[key]=min(lookup.get(key,float("inf")),floor(bound+1e-5))


def old_references():
    archive=PREVIOUS/"experiments_tpds_final"
    archived=prior.load(archive/"summary_final.json")
    protocol=prior.load(PREVIOUS/"protocol_final.json")
    names={"ultra80_seed1301":"ultra","edge120_hetero_A":"hetero","edge120_corr_A":"corr"}
    out={}
    for c in archived["cases"]:
        if c["phase"]!="C":
            continue
        name=names[c["label"]]
        inp=OUT/f"input_{name}.json"
        refpath=PREVIOUS.parent/"tpds_v25_20261201/experiments_tpds"/f"input_{c['label']}.json"
        # Re-serialization preserves values but the byte hashes can differ.
        assert prior.load(inp)==prior.load(refpath)
        out[name]=c["objective_bounds"]
    certificates={}
    hashes={str((archive/"summary_final.json").relative_to(ROOT.parent)):prior.sha(archive/"summary_final.json")}
    for job in protocol["jobs"]:
        if job["phase"]!="C" or "milp" not in job["method"]:
            continue
        path=archive/f"{job['key']}.json.gz"
        assert path.exists(),path
        hashes[str(path.relative_to(ROOT.parent))]=prior.sha(path)
        r=read_run(path)
        assert job==r["job"],path
        for q in r["queries"]:
            s=q["solution"]
            if s.get("optimal"):
                point=names[job["label"]],q["K"],q["B"]
                assert certificates.get(point,s["value"])==s["value"],point
                certificates[point]=s["value"]
    return out,certificates,hashes


def summarize():
    protocol=prior.load(ROOT/"protocol_revision.json")
    primary_hash=prior.sha(ROOT/"protocol_revision.json")
    supplements={}
    for supplement in ("protocol_tolerance.json","protocol_lpt_correction.json"):
        path=ROOT/supplement
        if not path.exists():
            continue
        calibration=prior.load(path)
        assert calibration["primary_sha256"]==primary_hash
        for label,spec in calibration["datasets"].items():
            assert protocol["datasets"][label]==spec
        protocol["jobs"].extend(calibration["jobs"])
        for field in ("queries","sources"):
            for name,digest in calibration[field].items():
                assert protocol[field].get(name,digest)==digest
                protocol[field][name]=digest
        supplements[path.name]=prior.sha(path)
    for path,digest in protocol["sources"].items():
        assert prior.sha(ROOT/path)==digest,path
    insts={label:load_instance(x) for label,x in protocol["datasets"].items()}
    upper,lower,exact,lp=({} for _ in range(4))
    archived,integer_certificates,ref_hashes=old_references()
    for label,bounds in archived.items():
        for v in bounds:
            point=label,v["K"],v["B"]
            if v["exact"] is not None:
                exact[point]=v["exact"]
                assert integer_certificates.get(point,v["exact"])==v["exact"],point
            update_bound(upper,point,v["upper"])
    groups=defaultdict(list)
    signatures={}
    count=Counter()
    archived=0
    for label,spec in protocol["datasets"].items():
        assert prior.sha(OUT/spec["path"])==spec["sha"],label
    for j in protocol["jobs"]:
        path=OUT/f"{j['key']}.json.gz"
        rss_path=OUT/f"{j['key']}.rss.json"
        if not(path.exists() and rss_path.exists()):
            continue
        r=read_run(path)
        assert r["job"]==j
        archived+=1
        count[r["status"]]+=1
        spec=protocol["datasets"][j["label"]]
        klabel=j["label"]
        if r["status"]!="error":
            assert len(r["cpus"])==j["p"]
            expected=[g[0] for g in protocol["cores"]]+[c for g in protocol["cores"] for c in g[1:]]
            assert sorted(expected[:j["p"]])==r["cpus"]
        stem=(j["stage"],klabel,j["method"],j["p"])
        rec={k:v for k,v in r.items() if k!="queries"}
        rec.update(prior.load(rss_path))
        rec["raw_sha256"]=prior.sha(path)
        qfile=OUT/j["query"]
        assert prior.sha(qfile)==protocol["queries"][j["query"]]
        qdata=prior.load(qfile)
        if isinstance(qdata,list):
            qdata={"default":qdata}
        if r["status"]=="complete":
            assert set(r["queries"])==set(qdata)
        rec["streams"]={}
        for sequence,queries in r["queries"].items():
            assert [[q["K"],q["B"]] for q in queries]==qdata[sequence][:len(queries)]
            if r["status"]=="complete":
                assert len(queries)==len(qdata[sequence])
            stream=[]
            for q in queries:
                k,b=q["K"],q["B"]
                ans=q["answer"]
                point=klabel,k,b
                if "assignment" in ans:
                    if spec["gang"]:
                        chk=check_gang(insts[klabel],ans["assignment"],k,b)
                        assert all(chk[z]==ans[z] for z in ("K","B","value"))
                    else:
                        prior.independent(insts[klabel],ans,k,b)
                    count["witnesses"]+=1
                    val=ans["value"]
                    lower[point]=max(lower.get(point,0),val)
                    if ans.get("optimal"):
                        assert exact.get(point,val)==val,(point,val,exact.get(point),j)
                        exact[point]=val
                        if j["method"].startswith(("path","col")) or j["method"] in ("reference","one"):
                            integer_certificates[point]=val
                    update_bound(upper,point,ans.get("dual_bound"))
                elif ans.get("lp_bound") is not None:
                    bound=ans["lp_bound"]
                    if not j["method"].startswith("lp_path"):
                        assert abs(lp.get(point,bound)-bound)<1e-4
                        lp[point]=bound
                    update_bound(upper,point,bound)
                stream.append((point,q["pure_ms"],q["check_ms"],
                               {k:v for k,v in ans.items() if k!="assignment"}))
            rec["streams"][sequence]=stream
            if r["status"]=="complete" and (j["stage"],j["method"]) in (
                ("interval","point"),("interval","index"),("scale","index"),("scale","static"),("scale","lpt")):
                values=[x[-1]["value"] for x in stream]
                group=j["stage"],klabel
                assert signatures.get(group,values)==values,j
                signatures[group]=values
        groups[stem].append(rec)
    for point,v in lower.items():
        assert v<=upper.get(point,v), (point,v,upper.get(point))
        if point in exact:
            assert v<=exact[point]<=upper.get(point,exact[point]),(point,v,exact[point],upper.get(point))
        elif v==upper.get(point):
            exact[point]=v
    rows=[]
    orders=defaultdict(dict)
    for (stage,label,method,p),runs in sorted(groups.items()):
        ok=[r for r in runs if r["status"]=="complete"]
        def metric(field):
            return distribution([r[field] for r in ok if r.get(field) is not None])
        row=dict(stage=stage,label=label,method=method,p=p,n=len(runs),complete=len(ok),
                 states=dict(Counter(r["status"] for r in runs)),
                 reasons=sorted({r["reason"] for r in runs if r.get("reason")}),
                 diagnostics=[r.get("log",[])[-6:] for r in runs if r["status"]=="error"],
                 raw_hashes=[r["raw_sha256"] for r in runs],
                 projection=next((r["preflight"] for r in runs if r.get("preflight")),None))
        for k in ("build_ms","local_ms","logical_bytes","peak_rss_bytes","phase_a","phase_b","partition_ms",
                  "blocks","concentration","work","labels","max_labels","max_exact","slots","retained_rss_bytes"):
            row[k]=metric(k)
        if ok and "frontiers" in ok[0]:
            row["frontiers"]=ok[0]["frontiers"]
            assert all(r["frontiers"]==row["frontiers"] for r in ok)
        plans=[]
        for r in ok:
            if r.get("worker_profiles"):
                plans.extend([prof for prof in r["worker_profiles"] if len(prof["pair_count"])==p])
        if plans:
            estimates,active,sort,wait,dispatch=[],[],[],[],[]
            for plan in plans:
                estimates.extend(plan["estimated"])
                active.extend(plan["active_ms"])
                sort.extend(plan["sorting_ms"])
                wait.extend(plan["wait_proxy_ms"])
                dispatch.append(plan["dispatch_and_barrier_ms"])
            matrix=np.corrcoef(np.log1p(estimates),np.log1p(active))
            row["workers"]=dict(active=distribution(active),sorting=distribution(sort),wait=distribution(wait),
                                dispatch=distribution(dispatch),proxy_correlation=(float(matrix[0,1])
                                if np.isfinite(matrix[0,1]) else None))
        names=list(dict.fromkeys(name for r in ok for name in r["streams"]))
        measurements={}
        for name in names:
            runs_order=[r for r in ok if name in r["streams"]]
            seqs=[r["streams"][name] for r in runs_order]
            if not seqs or not seqs[0]:
                continue
            build=np.asarray([r["build_ms"] for r in runs_order])[:,None]
            pure=np.asarray([[q[1] for q in seq] for seq in seqs])
            audit=np.asarray([[q[1]+q[2] for q in seq] for seq in seqs])
            pp=build+np.cumsum(pure,axis=1)
            aa=build+np.cumsum(audit,axis=1)
            info=dict(pure=distribution(pp[:,-1]),checked=distribution(aa[:,-1]),
                      pure_tail=tails(pure[:,1:].ravel()),checked_tail=tails(audit[:,1:].ravel()),
                      reference_points=sum(q[0] in exact for q in seqs[0]),
                      certificate_points=sum(q[0] in integer_certificates for q in seqs[0]),
                      upper_points=sum(q[0] in upper for q in seqs[0]),
                      lp_points=sum(q[0] in lp for q in seqs[0]),
                      objective_gaps=[],bound_gaps=[],bound_only_gaps=[],lp_gaps=[],price_gaps=[],price_residuals=[],
                      certified=0,zero=0,no_incumbent=0,zero_no_incumbent=0,unique_points=len(set(q[0] for q in seqs[0])))
            times=defaultdict(list)
            for seq in seqs:
                for point,_,_,ans in seq:
                    if "value" in ans:
                        v=ans["value"]
                        info["certified"]+=bool(ans.get("optimal"))
                        info["zero"]+=v==0
                        info["no_incumbent"]+=ans.get("valid_incumbent") is False
                        info["zero_no_incumbent"]+=v==0 and ans.get("valid_incumbent") is False
                        if point in exact:
                            z=gap(exact[point],v)
                            info["objective_gaps"].append(z)
                            if stage=="calibration":
                                assert z<=runs_order[0]["job"]["ppm"]/10000+1e-9,(method,point,z)
                            elif method in ("index","point","balanced","chain","b1","b2","b4","b8","r1","r3","r4","lpt","static"):
                                assert z<=5+1e-9,(method,point,z)
                        if point in upper:
                            bound_gap=gap(min(upper[point],exact.get(point,upper[point])),v)
                            info["bound_gaps"].append(bound_gap)
                            if point not in exact:
                                info["bound_only_gaps"].append(bound_gap)
                        if method.startswith("dual"):
                            bound=ans["dual_bound"]
                            info["price_gaps"].append(gap(bound,v))
                            if point in lp and lp[point]>0:
                                assert bound>=lp[point]-1e-5
                                info["price_residuals"].append(100*(bound-lp[point])/lp[point])
                    elif ans.get("lp_bound") is not None and exact.get(point):
                        info["lp_gaps"].append(100*(ans["lp_bound"]-exact[point])/exact[point])
                    for k,v in ans.get("timing_ms",{}).items():
                        times[k].append(v)
            for key in ("objective_gaps","bound_gaps","bound_only_gaps","lp_gaps","price_gaps","price_residuals"):
                seq=info.pop(key)
                info[key]=dict(max=max(seq),mean=sum(seq)/len(seq)) if seq else None
            info["timing_ms"]={k:distribution(v) for k,v in times.items()}
            prefixes=(1,8,16,32,64,128,256,512,1024)
            info["prefix_pure"]={str(q):distribution(pp[:,q-1]) for q in prefixes if q<=pp.shape[1]}
            info["prefix_checked"]={str(q):distribution(aa[:,q-1]) for q in prefixes if q<=aa.shape[1]}
            if stage=="order":
                orders[label,name][method]=(info,pp,aa,[r["job"]["rep"] for r in runs_order])
            measurements[name]=info
        row["queries"]=measurements
        rows.append(row)
    for (label,order),methods in orders.items():
        warm=methods.get("dual_warm")
        if warm is None:
            continue
        for method,(info,x,y,reps) in methods.items():
            if method=="dual_warm" or len(reps)!=5 or warm[3]!=reps:
                continue
            info["crossover_pure"]=[cross(a,b) for a,b in zip(x,warm[1])]
            info["crossover_checked"]=[cross(a,b) for a,b in zip(y,warm[2])]
            info["median_curve_crossover_pure"]=cross(np.median(x,axis=0),np.median(warm[1],axis=0))
            info["median_curve_crossover_checked"]=cross(np.median(y,axis=0),np.median(warm[2],axis=0))
    status=dict(archives=archived,expected=len(protocol["jobs"]),counts=dict(count),
                protocol_sha256=primary_hash,supplemental_protocols=supplements,merge=prior.load(OUT/"merge_audit.json"))
    status["cloud"]=dict(physical_threads=protocol["physical_threads"],
                         scale_threads=protocol["scale_threads"],
                         dense_byte_limit=protocol["dense_byte_limit"],dense_cell_limit=protocol["dense_cell_limit"])
    if (OUT/"whole_index_audit.json").exists():
        status["end_to_end"]=prior.load(OUT/"whole_index_audit.json")
    summary=dict(status=status,results=rows)
    summary["reference_source_hashes"]=ref_hashes
    write(OUT/"summary_revision.json",summary)
    print(status)
    return summary


if __name__=="__main__":
    summarize()

