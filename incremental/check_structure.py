"""Test all trim schedules and isolate run coverage from utility range."""
import itertools
import math
import importlib.util
from pathlib import Path
from random import Random
import sys
from time import perf_counter

from increment import BASE, HERE, OUT, prior, runner, protocol_path
from affinity import bind
from audit_end_to_end import frontiers
from parallel_index import ParallelIndex, lookup, offsets, phase_b, row, run_end
from algorithms import thresholds
import numpy as np
from numba import set_num_threads


def schedule_audit():
    k,b=7,26
    out=[]
    for shape,block,r in (("hybrid",2,None),("hybrid",2,2),("balanced",5,None),("chain",1,None),
                          ("hybrid",5,2),("chain",1,2)):
        checks=0
        depth=None
        for seed in (27,99,501):
            fs=frontiers(seed)
            fs[0].extend([(1,1,0,{0:(1,1,0)})])
            fs[0]=sorted(fs[0],key=lambda x:x[:3])
            poss=[tuple(map(sum,zip(*(a[:3] for a in s)))) for s in itertools.product(*fs)]
            for eps in (1_000,50_000,250_000):
                a=ParallelIndex(fs,k,b,eps,block,4,shape=shape,period=r,runs=False)
                c=ParallelIndex(fs,k,b,eps,block,4,shape=shape,period=r,runs=True)
                def trim_depth(node):
                    def levels(n):
                        if n.children is None:
                            return 0
                        return 1+max(map(levels,n.children))
                    return levels(node)+1
                # For per-node every node in the actual tree trims. In periodic
                # mode only the scheduled spine and root steps trim.
                actual=trim_depth(c.root) if r is None else math.ceil((math.ceil(len(fs)/block)-1)/r)
                h=c.trim_count
                assert actual<=h
                depth=(h,actual)
                assert np.array_equal(a.root.table,c.root.table)
                for u,v in itertools.product(range(k+1),range(b+1)):
                    exact=max(p[2] for p in poss if p[0]<=u and p[1]<=v)
                    val,assignment=c.query(u,v)
                    assert (val,assignment)==a.query(u,v)
                    ka,ba,va=tuple(map(sum,zip(*assignment.values()))) if assignment else (0,0,0)
                    assert ka<=u and ba<=v and va==val
                    assert (1_000_000-eps)*exact<=1_000_000*val
                    checks+=1
        out.append(dict(shape=shape,block=block,period=r,H=depth[0],H_actual=depth[1],checks=checks))
    # Every zero case and singleton small bucket remains exact.
    empty=ParallelIndex([[(0,0,0,{})]]*17,0,0,100000,1,4)
    assert empty.query(0,0)==(0,{})
    assert np.array_equal(thresholds(9,100000,17),np.arange(1,11))
    chain=[[(0,0,0,{})]+[(1,j,2000+j,{i:(1,j,2000+j)}) for j in range(1,7)]
           for i in range(19)]
    for period in (None,1,3):
        point=ParallelIndex(chain,6,20,100000,1,4,period=period,runs=False)
        index=ParallelIndex(chain,6,20,100000,1,4,period=period,runs=True)
        for permits,cost in itertools.product(range(7),range(21)):
            accepted=min(permits,cost)
            optimum=2000*accepted+min(cost,6*accepted)
            value,witness=index.query(permits,cost)
            assert (value,witness)==point.query(permits,cost)
            assert 10*value>=9*optimum
    return out


def coverage_scan():
    results=[]
    for target in (0,.25,.5,.75,.93):
        # Fixed cost and value endpoints, label count and count rows. Internal
        # step placement alone determines the number of unit-slope labels.
        n=120
        run=round(target*n)
        table=np.array([(0,0,0)]+[(1,i+1,100+i+2*max(0,i-run+1)) for i in range(n)],dtype=np.int32)
        table[-1,2]=500
        ends=run_end(table)
        edges=thresholds(1000,50000,1)
        values=lookup(edges,1000)
        counts=[]
        for i in range(len(table)):
            if i==0 or ends[i-1]<=i:
                counts.append((i,int(ends[i])))
        covered=sum(j-i for i,j in counts if j-i>1)
        allowed=240
        ls=offsets(table,1)
        def execute(use_intervals):
            buf=np.full((3,len(edges),4),2147483647,np.int32)
            visited=sum(row(k,table,table,ls,ls,ends,ends,allowed,values,edges,buf[k],use_intervals) for k in range(3))
            return visited,phase_b(buf,allowed)
        a=execute(False)
        b=execute(True)
        assert all(np.array_equal(x,y) for x,y in zip(a[1],b[1]))
        samples=[]
        for rep in range(5):
            for mode in (bool(rep%2),not bool(rep%2)):
                start=perf_counter()
                for _ in range(250):
                    execute(mode)
                samples.append(dict(repeat=rep,interval=mode,ms=(perf_counter()-start)*4))
        def emissions(interval):
            runs=counts if interval else [(i,i+1) for i in range(len(table))]
            count=0
            for x,xe in runs:
                for y,ye in runs:
                    c=int(table[x,1]+table[y,1])
                    v=int(table[x,2]+table[y,2])
                    if c<=allowed:
                        reach=min(allowed-c,xe-x-1+ye-y-1)
                        count+=int(values[v+reach]-values[v]+1)
            return count
        results.append(dict(target=target,coverage=covered/len(table),ms=samples,
                            point_pairs=a[0],interval_pairs=b[0],point_emit=emissions(False),
                            interval_emit=emissions(True)))
    return results


def measured_emissions():
    """Count candidate writes on an untimed copy of the same compiled kernel."""
    path=HERE/"counting_kernel.py"
    source=(BASE/"parallel_index.py").read_text(encoding="utf-8")
    old="                work += 1"
    assert source.count(old)==1
    path.write_text(source.replace(old,"                work += qlast-q+1"),encoding="utf-8")
    spec=importlib.util.spec_from_file_location(path.stem,path)
    probe=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=probe
    spec.loader.exec_module(probe)
    runner.OUT=OUT
    plan=prior.load(protocol_path)
    result=[]
    for label in ("corr40","larger_U"):
        ds=plan["datasets"][label]
        k,b=ds["env"]
        instance=runner.load_instance(ds)
        frontiers=runner.exact_fronts(runner.core,instance,k,b,4)
        points=prior.load(OUT/f"queries_coverage_{label}.json")
        for m in ("point","index"):
            measured=probe.ParallelIndex(frontiers,k,b,50000,4,4,runs=m=="index")
            original=ParallelIndex(frontiers,k,b,50000,4,4,runs=m=="index")
            assert all(measured.query(*q)==original.query(*q) for q in points)
            result.append(dict(label=label,method=m,emissions=int(measured.work),pair_visits=int(original.work)))
    return result


def trim_inventory():
    """Calculate reserved and actual path depth using the frozen merge shapes."""
    protocol=prior.load(BASE/"protocol_revision.json")
    runner.OUT=BASE/"experiments"
    cases=[]
    try:
        for label in ("corr","ultra"):
            instance=runner.load_instance(protocol["datasets"][label])
            m=len(runner.core.decomposition(instance))
            for method in ("index","balanced","chain","b1","b2","b4","b8","r1","r3","r4"):
                b=2 if label=="corr" else 4
                period=None
                if method=="balanced":
                    b=m
                elif method=="chain":
                    b=1
                elif method.startswith("b"):
                    b=int(method[1:])
                    period=2
                elif method.startswith("r"):
                    b=2
                    period=int(method[1:])
                blocks=[min(b,m-x) for x in range(0,m,b)]
                steps=len(blocks)-1
                if period:
                    h=actual=math.ceil(steps/period)
                else:
                    h=1+(min(m,b)-1).bit_length()+steps
                    actual=max(1+(size-1).bit_length()+len(blocks)-max(1,j)-1
                               for j,size in enumerate(blocks))
                    if steps:
                        actual=max(actual,1+(blocks[0]-1).bit_length()+steps)
                assert actual<=h
                cases.append(dict(label=label,method=method,components=m,block=b,period=period,
                                  H=h,H_actual=actual,delta=.05/h if h else 0.))
    finally:
        runner.OUT=OUT
    return cases


if __name__=="__main__":
    with runner.v2.lock("dispatch.lock"):
        bind(4)
        set_num_threads(4)
        prior.save(OUT/"structure_audit.json",dict(schedules=schedule_audit(),coverage=coverage_scan(),
                                                 emissions=measured_emissions(),inventory=trim_inventory()))
