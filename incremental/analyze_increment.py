"""Audit supplemental records and build paired summaries without retiming controls."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import math
import sys

import numpy as np
from increment import BASE, HERE, OUT, prior, runner, protocol_path

HORIZONS=(32,64,128,256,512,1024)


def quantiles(values):
    return [float(x) for x in np.percentile(values,(25,50,75))] if len(values) else None


def crossing(a,b):
    misses=np.flatnonzero(a>=b)
    i=int(misses[-1])+2 if len(misses) else 1
    return i if i<=len(a) else None


def main():
    protocol=prior.load(protocol_path)
    for path,digest in protocol["sources"].items():
        assert prior.sha(HERE/path)==digest,path
    baseline=prior.load(BASE/"protocol_revision.json")
    assert prior.sha(BASE/"protocol_revision.json")==protocol["baseline_protocol"]
    assert all(prior.sha(OUT/f)==sig for f,sig in protocol["queries"].items())
    jobs=protocol["jobs"]
    runner.OUT=OUT
    instances={label:runner.load_instance(spec) for label,spec in protocol["datasets"].items()}
    exact={}
    references={}
    for label in ("corr","hetero","ultra","new_corr","new_hetero"):
        ref=BASE/"experiments"/f"order_{label}_window_32_0.json.gz"
        references[label]=prior.sha(ref)
        for q in runner.read_run(ref)["queries"]["row"]:
            assert q["answer"]["optimal"]
            exact[label,q["K"],q["B"]]=q["answer"]["value"]
    # The supplemental Corr40 exact controls cover the tolerance grid.
    for j in jobs:
        path=runner.raw_path(j)
        if path.exists() and j["method"]=="window" and j["stage"] in ("epsilon","replay"):
            rec=runner.read_run(path)
            if rec["status"]=="complete":
                for qs in rec["queries"].values():
                    for q in qs:
                        key=j["label"],q["K"],q["B"]
                        v=q["answer"]["value"]
                        assert exact.get(key,v)==v,key
                        exact[key]=v
    measurements=defaultdict(list)
    curves={}
    counts=Counter()
    groups=defaultdict(dict)
    scaled=[]
    checked=0
    hashes={}
    diagnostics=[]
    certs=defaultdict(set)
    for j in jobs:
        path=runner.raw_path(j)
        rss=OUT/f"{j['key']}.rss.json"
        if not(path.exists() and rss.exists()):
            continue
        rec=runner.read_run(path)
        counts[rec["status"]]+=1
        hashes[j["key"]]=[prior.sha(path),prior.sha(rss)]
        if rec["status"]!="complete":
            diagnostics.append((j["key"],rec["status"],rec.get("reason")))
            continue
        assert rec["job"]==j
        cores=protocol["cores"]
        mask=[g[0] for g in cores]+[c for g in cores for c in g[1:]]
        assert rec["cpus"]==sorted(mask[:j["p"]])
        label=j["label"]
        method="memo" if j.get("memo") else j["method"]
        stage=j["stage"]
        key=(stage,label,method,j["p"])
        stream=prior.load(OUT/j["query"])
        if isinstance(stream,list):
            stream={"default":stream}
        assert set(stream)==set(rec["queries"])
        errors=[]
        cert=0
        zeros=no_inc=0
        for order,qs in rec["queries"].items():
            assert [(q["K"],q["B"]) for q in qs]==list(map(tuple,stream[order]))
            pure=[]
            audit=[]
            hit=0
            for q in qs:
                ans=q["answer"]
                k,b=q["K"],q["B"]
                assert "assignment" in ans
                runner.prior.independent(instances[label],ans,k,b)
                checked+=1
                v=ans["value"]
                opt=exact.get((label,k,b))
                if opt is not None:
                    assert 0<=v<=opt,(label,method,k,b,v,opt)
                    error=(opt-v)/max(1,opt)*100
                    errors.append(error)
                    if "ppm" in j:
                        assert error<=j["ppm"]/10000+1e-9
                    if method in ("path10000","reference") and ans["optimal"]:
                        assert v==opt
                        cert+=1
                        certs[label].add((k,b))
                hit+=bool(ans.get("memo_hit"))
                missing=ans.get("valid_incumbent") is False
                no_inc+=missing
                zeros+=v==0 and not missing
                pure.append(q["pure_ms"])
                audit.append(q["pure_ms"]+q["check_ms"])
            if stage=="replay":
                curves[label,order,method,j["rep"]]=(rec["build_ms"]+np.cumsum(pure),
                                                      rec["build_ms"]+np.cumsum(audit),hit)
        front=rec.get("frontiers",{})
        entry=dict(build=rec["build_ms"],rss=prior.load(rss)["peak_rss_bytes"],
                   labels=rec.get("labels"),coverage=front["covered"]/front["total"] if front else None,
                   work=rec.get("work"), slots=rec.get("slots"), post_a=rec.get("phase_b"),
                   errors=[float(np.percentile(errors,p)) for p in (50,95,99,100)] if errors else [],
                   certificates=cert,missing=no_inc,valid_zero=zeros)
        profiles=rec.get("worker_profiles",[])
        if profiles:
            entry["workers"]={name:quantiles([x for w in profiles for x in w[name]])
                              for name in ("active_ms","sorting_ms","wait_proxy_ms","estimated","pair_count")}
            entry["worst_group_ms"]=max(max(w["active_ms"]) for w in profiles)
            entry["max_estimate_correlation"]=float(np.corrcoef(
                np.log1p([x for w in profiles for x in w["estimated"]]),
                np.log1p([x for w in profiles for x in w["pair_count"]]))[0,1]) if entry["work"] else None
            if not math.isfinite(entry["max_estimate_correlation"] or 0):
                entry["max_estimate_correlation"]=None
        measurements[key].append(entry)
    summaries=[]
    for (stage,label,method,p),rows in sorted(measurements.items()):
        item=dict(stage=stage,label=label,method=method,p=p,repeats=len(rows),raw=rows)
        item.update({k:quantiles([x[k] for x in rows if x.get(k) is not None])
                     for k in ("build","rss","labels","coverage","work","slots","post_a","worst_group_ms","max_estimate_correlation")})
        item["max_gap"]=max((x["errors"][-1] for x in rows if x["errors"]),default=None)
        summaries.append(item)
    for (label,order,method,rep),(pure,audit,hit) in curves.items():
        if method=="memo" or (label,order,"memo",rep) not in curves:
            continue
        mem_p,mem_a,mem_hits=curves[label,order,"memo",rep]
        groups[label,order,method][rep]=dict(pure=[float(pure[n-1]) for n in HORIZONS],
            audit=[float(audit[n-1]) for n in HORIZONS],
            memo_pure=[float(mem_p[n-1]) for n in HORIZONS],
            memo_audit=[float(mem_a[n-1]) for n in HORIZONS],
            q_pure=crossing(pure,mem_p),q_audit=crossing(audit,mem_a),memo_hits=mem_hits)
    replay=[dict(label=k[0],order=k[1],method=k[2],rep=r,**v) for k,rows in sorted(groups.items()) for r,v in sorted(rows.items())]
    result=dict(planned=len(jobs),archived=sum(counts.values()),counts=dict(counts),checked=checked,
                results=summaries,replay=replay,horizons=HORIZONS,trace=protocol["trace"],
                hashes=hashes,reference_hashes=references,diagnostics=diagnostics,
                certificate_points={k:len(v) for k,v in certs.items()})
    prior.save(HERE/"analysis.json",result)
    print(dict(archived=result["archived"],counts=dict(counts),checked=checked,
               certificates=result["certificate_points"],replay=len(replay)),flush=True)


if __name__=="__main__":
    main()
