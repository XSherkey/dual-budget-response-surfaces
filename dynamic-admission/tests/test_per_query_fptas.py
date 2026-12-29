"""Budget-exhaustive independent value and executable witness checks."""
import itertools
import random
import pytest
from test_wadc_oracle import DROP, item, front, exact_dp
from per_query_fptas import PerQueryFPTAS, MemoizedPerQueryFPTAS
from cloud_exact import ExactDP
from vw_decoupled_index import VWDecoupledIndex


def verify(fs,k,b,result,opt,ppm):
    v,w = result
    assert set(w) <= {p for f in fs for *_,plan in f for p in plan}
    for f in fs:
        tasks = {p for *_,plan in f for p in plan}
        assert {p:w[p] for p in tasks if p in w} in [row[3] for row in f]
    assert len(w)<=k and sum(z[1] for z in w.values())<=b
    assert sum(z[2] for z in w.values())==v
    assert v<=opt and v*1_000_000>=opt*(1_000_000-ppm)


@pytest.mark.parametrize('seed',[2,17,41])
def test_every_budget(seed):
    rng = random.Random(seed)
    fs = [[DROP]+[item(f't{i}',j,rng.randrange(900,1500),str(j))
                  for j in range(1,5)] for i in range(5)]
    fs[0].append((2,4,2380,{'t0':('x',2,1180),'z':('y',2,1200)}))
    K,B = 6,12
    opt = exact_dp(fs,K,B)
    brute = [(sum(a),sum(c),sum(v)) for a,c,v,_ in
             (zip(*choice) for choice in itertools.product(*fs))]
    models = [ExactDP(fs,K,B,inverse=inv) for inv in (True,False)]
    for typ in (PerQueryFPTAS,MemoizedPerQueryFPTAS):
        m = typ(fs,threads=2)
        for k,b in itertools.product(range(K+1),range(B+1)):
            best = max(v for a,c,v in brute if a<=k and c<=b)
            assert opt[k,b]==best
            for dp in models:
                verify(fs,k,b,dp.query(k,b),best,0)
            ans = m.query(k,b)
            verify(fs,k,b,ans,best,50000)
            assert m.u_q == sum(max(v for a,c,v,_ in f if a<=k and c<=b) for f in fs)
            if typ is MemoizedPerQueryFPTAS:
                ans[1].clear()
                verify(fs,k,b,m.query(k,b),best,50000)
        assert m.solves==(K+1)*(B+1)


def test_empty_and_memo_epoch():
    m = MemoizedPerQueryFPTAS([[item('a',3,7)]],measure=True)
    assert m.query(0,0)==(0,{})
    assert m.query(1,3)[0]==7
    m.replace_fronts([[item('b',3,7)]])
    assert list(m.query(1,3)[1])==['b']
    assert m.memory_breakdown()['P']>0


def test_no_stop_propagates_through_equal_tables():
    fs = [front(i) for i in range(8)]
    x = VWDecoupledIndex(fs,8,32,mode='NB-VW-NoStop',threads=2,cache=True)
    x.query_value(8,32)
    assert 't0' in x.query(8,32)[1]
    fs[0] = front(42)
    s = x.update({0:fs[0]})
    assert s.early_stops==0 and s.affected_value_nodes==3
    assert x.witness_epoch==1 and x.value_cache and not x.witness_cache
    assert 't42' in x.query(8,32)[1] and 't0' not in x.query(8,32)[1]
    assert x.update({}).affected_value_nodes==0 and x.witness_epoch==1
    assert not x.coupled and all(not hasattr(n,'stable_ids') for n in x.nodes)

def test_crossovers_and_exact_gap():
    from pathlib import Path
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
    from cloud_common import cumulative,crossover,gap
    assert cumulative([(10,[2,1]),(0,[3]),(7,[1,2])])==[12,13,16,24,26]
    assert crossover([1,3,5,7],[2,3,6,8])==3
    assert crossover([1,6,7,8],[2,4,6,9])==4
    assert crossover([1,3],[2,3]) is None
    assert crossover([0,1],[1,2])==1
    assert gap(0,0)==0 and gap(19,20)==5
    with pytest.raises(AssertionError):
        gap(1,0)


def test_physical_placement_and_matrix():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
    from cloud_common import matrix,ALL,ABL,SCALE,SUPP,NS,WB,sweep
    from affinity import select
    topo = '# test\n0,1,0,0\n1,1,0,0\n2,1,1,1\n3,2,1,1'
    assert select(topo,range(4),2)['nodes']==[1]
    assert select(topo,range(4),3)['policy']=='--localalloc'
    with pytest.raises(RuntimeError):
        select(topo,range(4),4)
    jobs = list(matrix())
    assert len({j['key'] for j in jobs})==len(jobs)
    for r in range(5):
        block = [j for j in jobs if j['rep']==r]
        assert {j['series'] for j in block if j['suite']=='A'}==set(ALL)
        assert {j['series'] for j in block if j['mode']==NS}==set(ABL)
        assert {j['series'] for j in block if j['mode']==WB}==set(SUPP)
        assert {(j['series'],j['p']) for j in block if j['suite']=='C'}==set(itertools.product(SCALE,[1,4,16,32]))
    orders = sweep(320,320)
    for label in ['random','jump','row-serpentine']:
        assert sorted(orders[label])==orders['monotone']
    assert orders['jump'][1]==orders['monotone'][-1]


def test_warm_dual_empty_epoch_and_dirty_epoch():
    from pathlib import Path
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
    from cloud_worker import e2e
    from cloud_common import snapshots,rebuild,check_fronts
    models = {}
    for i,(ds,inst,groups,f) in enumerate(snapshots('PAI-event1',False)):
        ids = sorted(map(int,f['fronts']))
        if not i:
            fronts = [None]*ds['M']
        for ix,frontier in rebuild(inst,groups,ds,ids,2).items():
            fronts[ix] = frontier
        check_fronts(f,fronts)
        before = models.copy()
        result = e2e(None,fronts,inst,f,i,models,2,True,bool(ids),0)
        if i and not ids:
            assert all(models[k] is before[k] and z['setup']==0 for k,z in result.items())
            assert result['monotone']['hits']==8
        if i and ids:
            assert i>1 and all(models[k] is not before[k] for k in models)
            assert all(z['setup']>0 for z in result.values())
            break
    else:
        pytest.fail('expected both empty and dirty frames')


def test_invalid_witness_is_rejected():
    from pathlib import Path
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
    from cloud_common import snapshots,audit
    ds,inst,_,_ = next(snapshots('PAI-5min',True))
    name = next(iter(inst.weights))
    with pytest.raises(AssertionError):
        audit(inst,(ds['K'],ds['B']),(0,{name:inst.routes[name][0]}))
    with pytest.raises(AssertionError):
        audit(inst,(ds['K'],ds['B']),(inst.weights[name],{'expired':inst.routes[name][0]}))


def test_memory_phase_boundaries():
    from pathlib import Path
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
    from cloud_common import matrix,EX,VW
    from cloud_worker import execute
    for suite,mode,phase in [('A-Mem',VW,'update'),('E-Mem',EX,'service')]:
        j = next(j for j in matrix(True) if j['suite']==suite and j['mode']==mode)
        z = execute(j)
        assert z['memory']['build']['rss']>0
        assert z['rows'][-1]['os_memory']==z['memory'][phase]
        assert z['memory'][phase]['sampled_peak']>=z['memory'][phase]['rss']


def test_suite_e_prefixes_match_independent_batches():
    import sys
    from pathlib import Path
    import numpy as np
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
    from cloud_common import EX,PQ,MPQ,ORDERS,sweep
    from cloud_worker import timed
    from summarize_cloud_v4 import reduce_e,validate_e

    fs = [[DROP]+[item('a',i,1000+i) for i in range(1,13)],front(1,6)]
    orders = sweep(4,20)
    def cold(mode):
        if mode=='FB':
            return VWDecoupledIndex(fs,4,20,threads=1,mode='FB')
        if mode==EX:
            return ExactDP(fs,4,20)
        return (PerQueryFPTAS if mode==PQ else MemoizedPerQueryFPTAS)(fs,threads=1)

    # Real solvers, deterministic timing fixtures. A reversal after query 16
    # must affect only longer prefixes. Independent wall clocks cannot be equal.
    def costs(mode,q):
        if mode=='FB':
            return 80,[10 if i!=16 else 140 for i in range(q)]
        return 10,[18]*q

    block = {}
    for m in ('FB',EX,PQ,MPQ):
        rows = []
        names = ORDERS if m in ('FB',EX) else ORDERS[:2] if m==PQ else ORDERS[2:]
        for order in names:
            x = cold(m)
            req = orders[order]
            if m in (PQ,MPQ):
                _,ans,solved = timed(x.query,req,solver=x)
            else:
                ans = [x.query(*kb) for kb in req]
                solved = None
            setup,ns = costs(m,1024)
            rows.append(dict(order=order,q=1024,values=[a[0] for a in ans],
                             solved=solved,setup=setup,ns=ns,audit_ns_list=list(range(1,1025))))
        validate_e(dict(mode=m,suite='E',rep=0,smoke=False),rows)
        block[m] = dict(rows=rows)
    reduced = []
    reduce_e({},block,reduced)
    assert len(reduced)==36
    for z in reduced:
        q,m,order = z['q'],z['mode'],z['order']
        if q==1024:
            continue
        req = orders[order][:q]
        independent = cold(m)
        ans = [independent.query(*kb)[:2] for kb in req]
        vals = [a[0] for a in ans]
        raw = next(r for r in block[m]['rows'] if r['order']==order)
        assert vals==raw['values'][:q]
        assert z['solves']==getattr(independent,'solves',None)
        if m==MPQ:
            assert z['solves']==len(set(req))
            plain = cold(PQ)
            assert ans==[plain.query(*kb) for kb in req]
        exact = cold(EX)
        opts = [exact.value(*kb) for kb in req]
        assert z['max_gap_pct']==max(100*(o-v)/o if o else 0 for o,v in zip(opts,vals))
        setup,ns = costs(m,q)
        fb_setup,fb_ns = costs('FB',q)
        assert z['setup_ms']==setup/1e6 and z['service_ms']==(setup+sum(ns))/1e6
        assert z['audit_ms']==sum(range(1,q+1))/1e6
        assert z['over_FB']==(setup+sum(ns))/(fb_setup+sum(fb_ns))
        for pct in (50,95,99):
            assert z[f'p{pct}_us']==np.percentile(ns,pct)/1000
        if m in (PQ,MPQ):
            faster = [fb_setup+sum(fb_ns[:i]) < setup+sum(ns[:i]) for i in range(1,q+1)]
            want = next((i+1 for i in range(q) if all(faster[i:])),None)
            assert z['Q_star_FPTAS']==want==(9 if q==16 else 26)
    assert any(z['max_gap_pct']>0 for z in reduced if z['q']==32)


@pytest.mark.parametrize('smoke,n',[(False,64),(True,8)])
def test_pq_memory_grid_maximum(smoke,n):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
    from cloud_common import sweep
    from cloud_worker import pq_memory_sample
    grid = sweep(893,15730)['row-serpentine']
    peak = tuple(map(max,zip(*grid)))
    assert peak!=grid[-1]
    sample = pq_memory_sample(grid,smoke)
    assert len(sample)==len(set(sample))==n and peak in sample
    assert sample==pq_memory_sample(grid,smoke)
    stride = 1024//n
    assert all(pt in grid[i*stride:(i+1)*stride] for i,pt in enumerate(sample))


@pytest.mark.parametrize('mode',['FB','Exact-DP'])
def test_read_only_build_rotation(mode,monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
    import cloud_worker as worker
    from summarize_cloud_v4 import validate_e
    from unittest.mock import Mock
    name = 'tree' if mode=='FB' else 'ExactDP'
    counter = Mock(wraps=getattr(worker,name))
    monkeypatch.setattr(worker,name,counter)
    for rep in range(5):
        job = dict(suite='E',mode=mode,series='PAI-5min',p=2,smoke=True,rep=rep)
        rows = worker.static(job)['rows']
        validate_e(job,rows)
        assert rows[0]['order']==worker.ORDERS[rep%4]
        assert counter.call_count==rep+1

