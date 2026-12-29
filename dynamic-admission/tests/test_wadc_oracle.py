"""V3 independent cell, execution and all-budget oracles."""
from collections import Counter, defaultdict
from itertools import product, combinations
from pathlib import Path
import random
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import witness_identity as wi
import static_reference as st
from dynamic_index import DynamicApproxIndex as Index
from wadc_kernels import INF, _offer2, diff_rows, third_ranks

DROP = (0,0,0,{})
def item(task,b,v,tag="a"):
    return (1,b,v,{task:(tag,b,v)})

def front(i,n=4,offset=0):
    return [DROP]+[item(f"t{i}",j,2*j+offset) for j in range(1,n+1)]

def exact_dp(fs,K,B):
    best=np.zeros((K+1,B+1),np.int64)
    for f in fs:
        old=best.copy()
        for k,b,v,_ in f:
            if k<=K and b<=B:
                np.maximum(best[k:,b:],old[:K+1-k,:B+1-b]+v,out=best[k:,b:])
    return best

def cell_oracle(x,n):
    l,r=(x.nodes[i] for i in n.children)
    cells=defaultdict(dict)
    for (i,a),(j,b) in product(enumerate(l.table),enumerate(r.table)):
        k,c,v=map(int,a+b)
        if k>x.K or c>x.B:
            continue
        key=(k,int(x.universal_edges.searchsorted(v,side="right")))
        candidate=(c,-v,i,j)
        cells[key][i]=min(cells[key].get(i,candidate),candidate)
    return {key:sorted(opts.values()) for key,opts in cells.items()}

def check_cells(x,n,ref):
    cells=cell_oracle(x,n)
    for rank in range(n.reps.c):
        want={key:(cs[rank][0],-cs[rank][1]) for key,cs in cells.items() if len(cs)>rank}
        def actual(obj):
            vals=obj.representative_cells(n.node_id,include_backup=rank==1)
            return vals[1] if rank else vals
        got=actual(x)
        assert got.keys()==want.keys()==actual(ref).keys()
        assert got==want==actual(ref)
        arr=(n.reps.materialize_backup if rank else n.reps.materialize)(len(x.universal_edges))
        for key,(cost,value) in got.items():
            i,j=map(int,arr[key][2:])
            a,b=(x.nodes[k].table[t] for k,t in zip(n.children,(i,j)))
            assert tuple(a+b)==(key[0],cost,value)
            if rank:
                assert i!=int(first[key][2])
        first=arr

def verify(x,fs,previous=None,**options):
    opts=dict(mode=x.mode,ppm=x.ppm,threads=1,persistence="all",block=x.block,
              hot_clusters=getattr(x,"hot_clusters",None),backups=x.backups)
    opts.update(options)
    ref=Index(fs,x.K,x.B,**opts)
    assert x.height==1+x.depth[x.root_id]
    assert set(i for i,n in enumerate(x.nodes) if n.reps is not None)==x.persist_ids
    versions={}
    assignments=[]
    all_ids=set()
    for i,n in enumerate(x.nodes):
        assert np.array_equal(n.table,ref.nodes[i].table)
        if n.reps is not None:
            check_cells(x,n,ref)
        plans=[]
        for j,row in enumerate(n.table):
            coord=tuple(map(int,row))
            if n.children is None:
                w=n.leaf_witnesses[j]
                assert (*coord,w) in fs[i]
                assert wi.canonical_witness(w)==n.exact_ids[j]
                assert n.hashes[j]==wi.leaf_hash(*coord,w)
                identity=(i,coord,wi.canonical_witness(w))
            else:
                l,r=n.children
                a,b=int(n.left_index[j]),int(n.right_index[j])
                left,right=x.nodes[l],x.nodes[r]
                assert np.array_equal(row,left.table[a]+right.table[b])
                assert tuple(n.exact_ids[j])==(left.stable_ids[a],right.stable_ids[b])
                assert n.hashes[j]==wi.internal_hash(*coord,left.hashes[a],right.hashes[b])
                u,v=assignments[l][a],assignments[r][b]
                assert u.keys().isdisjoint(v)
                w={**u,**v}
                identity=(i,coord,tuple(n.exact_ids[j]))
            sid,version=int(n.stable_ids[j]),int(n.versions[j])
            assert sid not in all_ids
            all_ids.add(sid)
            if previous is not None:
                if identity in previous:
                    assert (sid,version)==previous[identity]
                else:
                    assert version==x.epoch and sid>max((z[0] for z in previous.values()),default=0)
            assert 0<=version<=x.epoch
            versions[identity]=(sid,version)
            plans.append(w)
        assignments.append(plans)
    # Test instances give each task a route (resource, cost, value).
    # Membership in the current local frontier enforces the cohort's joint constraints.
    catalog={(task,route):i for i,f in enumerate(fs) for *_,w in f for task,route in w.items()}
    exact=exact_dp(fs,x.K,x.B)
    root=x.nodes[x.root_id]
    for K,B in np.ndindex(exact.shape):
        value,w=x.query(K,B)
        ix=x._query_index(root,K,B)
        assert w==assignments[x.root_id][ix]
        used=Counter()
        local=defaultdict(dict)
        c=v=0
        for task,route in w.items():
            i=catalog[task,route]
            resource,price,utility=route
            used[i,resource]+=1
            assert used[i,resource]<=1
            c+=price
            v+=utility
            local[i][task]=route
        for i,plan in local.items():
            assert any(row[3]==plan for row in fs[i])
        assert len(w)<=K and c<=B
        assert (len(w),c,v)==tuple(root.table[ix]) and v==value
        assert value<=exact[K,B] and value*1_000_000>=exact[K,B]*(1_000_000-x.ppm)
        assert value==ref.query(K,B)[0]
    return versions

def make(fs,**kw):
    return Index(fs,kw.pop("K",4),kw.pop("B",16),threads=1,
                 persistence=kw.pop("persistence","all"),**kw)

def test_true_cartesian_and_growth_remap():
    fs=[front(i,3) for i in range(4)]
    x=make(fs,ppm=0,tau=1)
    old=verify(x,fs)
    for change in (None,[DROP,item("t0",2,4),item("t0",4,9),
                           (2,5,14,{"t0":("a",4,9),"extra":("b",1,5)})],[DROP]):
        if change:
            fs[0]=change
            x.update({0:change})
            old=verify(x,fs,old)
        all_coords={tuple(sum(z) for z in zip(*(a[:3] for a in rows)))
                    for rows in product(*fs)}
        feasible={a for a in all_coords if a[0]<=x.K and a[1]<=x.B}
        pareto={a for a in feasible if not any(b!=a and b[0]<=a[0] and b[1]<=a[1]
                     and b[2]>=a[2] for b in feasible)}
        assert set(map(tuple,x.nodes[-1].table))==pareto
    y=make([front(0),front(1)],K=3,tau=1)
    y.update({0:[DROP,(2,2,12,{"x":("a",1,6),"y":("b",1,6)})]})
    assert y.nodes[-1].max_k==3
    verify(y,y.front_specs)

@pytest.mark.parametrize("c",[1,2])
def test_exhaustive_deletions(c):
    fs=[front(0),front(1)]
    for q in range(c):
        for deleted in combinations(range(5),q):
            x=make(fs,backups=c,tau=1)
            n=x.nodes[-1]
            a,b=x.nodes[:2]
            ids=np.array([i for i in range(5) if i not in deleted],np.int32)
            mapping=np.full(5,-1,np.int32)
            mapping[ids]=np.arange(len(ids))
            keep=a.table[ids]
            empty=keep[:0]
            co=st.offsets(keep,1)
            edges=x.universal_edges
            out,backup,stats=diff_rows(*n.reps.kernel_args(),mapping,np.arange(len(ids),dtype=np.int32),
                ids[:0],keep,empty,keep,b.table,co,st.offsets(empty,0),co,st.offsets(b.table,1),
                16,st.lookup(edges,16),edges,0,1.,1.,2,c==2,
                third_ranks(n.reps.reserve,n.reps.n_active) if c==2 else None)
            assert not stats[:,3:].any()
            # Include even deletion of the normally mandatory empty label at kernel level.
            a.table=keep
            cells=cell_oracle(x,n)
            for rank,dense in enumerate([out,backup][:c]):
                actual={tuple(k):tuple(dense[tuple(k)][:2]) for k in np.argwhere(dense[:,:,0]<INF)}
                expect={k:(z[rank][0],-z[rank][1]) for k,z in cells.items() if len(z)>rank}
                assert actual.keys()==expect.keys() and actual==expect
            if 0 not in deleted:
                x=make(fs,backups=c)
                changed=[fs[0][i] for i in ids]+[item("t0",5,10)]
                stats=x.update({0:changed})
                assert stats.q_u_sum==q and stats.thm2_applicable_nodes==1
                assert stats.fallback_scan_rows==stats.full_fallback_rows==stats.backup_maintenance_scan_rows==0
                verify(x,[changed,fs[1]])

def test_ties_all_equalities():
    choices=list(product(range(2),repeat=4))
    order=lambda z:(z[0],-z[1],z[2],z[3])
    for a,b,c in product(choices,repeat=3):
        assert st.prefer(*a,*b)==(order(a)<order(b))
        p=np.full((1,4),INF,np.int32)
        t=p.copy()
        for z in (a,b,c):
            _offer2(p,t,0,*z)
        ranked=sorted((min((z for z in (a,b,c) if z[2]==i),key=order)
                       for i in {a[2],b[2],c[2]}),key=order)
        assert tuple(p[0])==ranked[0]
        assert (t[0,0]==INF if len(ranked)==1 else tuple(t[0])==ranked[1])

@pytest.mark.parametrize("override",[None,7])
def test_stale_same_coordinate_and_collision(override):
    wi.set_force_hash_override(override)
    try:
        fs=[[DROP,item("task",1,7,"old")],front(1),front(2),front(3)]
        x=make(fs)
        prev=verify(x,fs)
        old=x.nodes[0]
        fs[0]=[DROP,item("task",1,7,"new")]
        x.update({0:fs[0]})
        m,add,keep,same=x._alignment(old,x.nodes[0])[0]
        assert not same and m.tolist()==[0,-1] and add.tolist()==[1] and not keep[1]
        assert x.query(1,1)==(7,{"task":("new",1,7)})
        verify(x,fs,prev)
        assert wi.canonical_witness({1:("x",)})!=wi.canonical_witness({"1":("x",)})
        with pytest.raises(ValueError):
            wi.align_frontiers(old.table,old.hashes,old.table,old.hashes)
    finally:
        wi.clear_force_hash_override()

def test_reviewer_bilateral():
    l1,l3=item("l1",0,50),item("l3",5,51)
    r1=item("r1",0,50)
    r2=(2,10,100,{"r2a":("u",5,50),"r2b":("v",5,50)})
    # l2 is the zero-selection label, so l2+r2 has k=2 and cost 10.
    fs=[[DROP,l1,l3],[DROP,r1,r2]]
    x=make(fs,tau=1,tau_bilateral=2,ppm=21000)
    prev=verify(x,fs)
    key=(2,int(x.universal_edges.searchsorted(100,side="right")))
    assert [z[0] for z in cell_oracle(x,x.nodes[-1])[key]]==[0,5,10]
    fs=[[DROP,l3],[DROP,r1,r2,item("r3",11,65)]]
    assert x.update(dict(enumerate(fs))).bilateral_two_step==1
    assert x.representative_cells()[key]==(5,101)
    assert set(x.query(2,5)[1])=={"l3","r1"}
    verify(x,fs,prev)

def test_intermediate_dominated_revival():
    old=[[DROP,item("l",1,2)],[DROP,item("r",3,7),item("s",8,10)]]
    new=[old[0]+[item("added",4,5)],[DROP,old[1][-1]]]
    mid=make([new[0],old[1]])
    assert (4,5) in mid.representative_cells().values()
    assert (1,4,5) not in map(tuple,mid.nodes[-1].table)
    x=make(old,tau=1,tau_bilateral=2)
    prev=verify(x,old)
    stats=x.update(dict(enumerate(new)))
    assert stats.bilateral_two_step==1 and stats.full_fallback_rows==0
    assert x.query(1,4)[0]==5 and (1,4,5) in map(tuple,x.nodes[-1].table)
    verify(x,new,prev)

def test_reorder_and_persistence():
    fs=[front(i,1) for i in range(8)]
    for mode,d in (("top2",2),("top3",3)):
        x=make(fs,persistence=mode)
        assert x.persist_ids=={i for i in range(8,15) if x.depth[14]-x.depth[i]<d}
        prev=verify(x,fs)
        assert x.update({0:fs[0][::-1]}).changed_nodes==0
        verify(x,fs,prev)

def test_heavy_state_machine():
    fs=[front(i,1) for i in range(4)]
    x=make(fs,persistence="heavy",persist_work=20,backups=2)
    prev=verify(x,fs)
    for step,size in enumerate([2,6,7,1]):
        fs[0]=front(0,size)
        fs[1]=front(1,6 if size>2 else 1)
        stt=x.update({0:fs[0],1:fs[1]})
        assert bool(x.nodes[4].reps)==(size>2)
        assert stt.promotions==int(step==1) and stt.demotions==int(step==3)
        assert any(n==4 for n,*_ in stt.node_deletions)==(step>=2)
        prev=verify(x,fs,prev)
    assert 4 in make([front(i,6) for i in range(4)],persistence="heavy",persist_work=20).persist_ids

def test_ten_epochs_top2():
    fs=[front(i,6) for i in range(4)]
    x=make(fs,backups=2,tau=1)
    prev=verify(x,fs)
    for epoch in range(10):
        fs[0]=[z for i,z in enumerate(front(0,6)) if i!=epoch%6+1]
        assert x.update({0:fs[0]}).unilateral_L>0
        prev=verify(x,fs,prev)

@pytest.mark.parametrize("mode",list(Index.MODES))
def test_random_30_epoch_all_budgets(mode):
    rng=random.Random(7721)
    fs=[front(i,4,160+i) for i in range(9)]
    x=make(fs,mode=mode,ppm=120000,backups=2 if mode.endswith("hotcold") else 1,
           tau=1,tau_bilateral=2,K=6,B=13,block=2)
    assert x.height==(6 if "spine" in mode else 5)
    prev=verify(x,fs)
    for _ in range(30):
        changes={}
        for i in rng.sample(range(9),rng.randint(1,4)):
            fs[i]=changes[i]=front(i,rng.randint(1,6),rng.randint(70,300))
        x.update(changes)
        prev=verify(x,fs,prev)

def test_parallel_hash_and_join():
    rng=np.random.default_rng(21)
    t=rng.integers(0,2**30,(1250,3),dtype=np.int32)
    h=rng.integers(0,2**64,(2,len(t)),dtype=np.uint64)
    assert np.array_equal(wi.parent_hashes(t,*h),[wi.internal_hash(*z,a,b) for z,a,b in zip(t,*h)])


def test_parallel_run_pruning_and_shrinking():
    fs=[[DROP]+[item(f'p{i}',a,a+32) for a in range(1,15)] for i in range(4)]
    for c in (1,2):
        x=Index(fs,4,21,threads=6,tau=1,ppm=40000,persistence='all',backups=c)
        current=fs.copy()
        prev=verify(x,current)
        for i in [0,1,2,3]:
            current[i]=[DROP]+fs[i][3:8]+[item(f'p{i}',10,44)]
            stats=x.update({i:current[i]})
            prev=verify(x,current,prev)
            mem=x.memory_breakdown()
            assert mem['s_ids_hashes']==sum(a.nbytes for n in x.nodes for a in
                                          (n.hashes,n.stable_ids,n.versions,n.exact_ids))
            assert mem['s_backups']==sum(n.reps.backup_bytes for n in x.nodes if n.reps)
            assert stats.s_total_persistent==mem['s_total_persistent']

def test_real_capacity_and_options_all_budgets():
    from local_reference import Instance, exact_fronts, checked
    from types import SimpleNamespace
    tasks=[f'p{i}' for i in range(8)]
    groups=[tasks[i:i+2] for i in range(0,8,2)]
    inst=Instance("tiny",{p:[(f'r{i//2}',),(p,)] for i,p in enumerate(tasks)},
        dict.fromkeys(tasks,2),dict.fromkeys(tasks+[f'r{i}' for i in range(4)],1),
        dict.fromkeys(tasks,[]),{}, {},{**dict.fromkeys(tasks,3),**{f'r{i}':1 for i in range(4)}})
    for epoch in range(5):
        inst.weights[tasks[epoch]]=epoch+4
        fs=exact_fronts(SimpleNamespace(decomposition=lambda _:groups),inst,6,12,1)
        if epoch==0:
            x=make(fs,K=6,B=12,backups=2)
        else:
            x.update({epoch//2:fs[epoch//2]})
        ref=make(fs,K=6,B=12,backups=2)
        for n in x.nodes[4:]:
            check_cells(x,n,ref)
        for k,b in np.ndindex((7,13)):
            v,w=x.query(k,b)
            record=checked(inst,w,k,b)
            ix=x._query_index(x.nodes[-1],k,b)
            assert (record['K'],record['B'],record['value'])==tuple(x.nodes[-1].table[ix])
            assert record['value']==v==ref.query(k,b)[0]
