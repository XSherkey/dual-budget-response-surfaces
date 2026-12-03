"""Check all integer budgets on small multi-component instances."""
from bootstrap import OUT
from exact_ablation import DensePacked
from parallel_index import ParallelIndex
from itertools import product
from random import Random
from numba import set_num_threads
import json


def frontiers(seed):
    rng=Random(seed)
    fs=[]
    for i in range(5):
        front=[(0,0,0,{})]
        for k in (1,2):
            start=rng.randint(2,7)*k
            u=rng.randint(80,140)*k
            for t in range(rng.randint(2,9)):
                triple=k,start+t,u+t
                front.append((*triple,{i:triple}))
        fs.append([x for x in front if not any(y[:3]!=x[:3] and y[0]<=x[0] and
                                          y[1]<=x[1] and y[2]>=x[2] for y in front)])
    return fs


def run():
    set_num_threads(6)
    exact_checks=pair_checks=0
    for seed in (27,99,501):
        fs=frontiers(seed)
        options=[tuple(map(sum,zip(*(x[:3] for x in seq)))) for seq in product(*fs)]
        K,B=7,26
        expected={(k,b):max(v for a,c,v in options if a<=k and c<=b)
                  for k,b in product(range(K+1),range(B+1))}
        exact=[DensePacked(fs,K,B,6,mode=m) for m in ("naive","crop","pack","window")]
        for model in exact:
            for (k,b),best in expected.items():
                v,w=model.query(k,b)
                a,c,z=tuple(map(sum,zip(*w.values()))) if w else (0,0,0)
                assert a<=k and c<=b and v==z==best
                exact_checks+=1
        # One ppm gives singleton buckets over this small utility range.
        # For a genuinely untrimmed traversal, use a single exact block below.
        for eps,r in product((1,10000,50000,250000),(None,1,2,4)):
            args=(fs,K,B,eps,2,6)
            point=ParallelIndex(*args,period=r,runs=False)
            interval=ParallelIndex(*args,period=r,runs=True)
            assert (point.root.table==interval.root.table).all()
            for (k,b),best in expected.items():
                v,w=interval.query(k,b)
                assert (v,w)==point.query(k,b)
                assert 1_000_000*v>=(1_000_000-eps)*best
                pair_checks+=1
        model=ParallelIndex(fs,K,B,50000,len(fs),6,period=2)
        assert model.trim_count==0
        for (k,b),best in expected.items():
            v,w=model.query(k,b)
            a,c,z=tuple(map(sum,zip(*w.values()))) if w else (0,0,0)
            assert a<=k and c<=b and v==z==best
            exact_checks+=1
    # Unit test for the uint32 branch: a single layer with one long run.
    f=[(0,0,0,{})]+[(1,i,i,{0:(1,i,i)}) for i in range(1,65537)]
    wide=DensePacked([f],1,65536,6,mode="window")
    assert wide.widths==[32] and wide.query(1,65536)==(65536,{0:(1,65536,65536)})
    return dict(exact_checks=exact_checks,paired_witness_checks=pair_checks,uint32=True)


if __name__=="__main__":
    audit=run()
    (OUT/"whole_index_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    print(audit)

