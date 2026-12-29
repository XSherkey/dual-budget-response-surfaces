"""V4.1 numeric and current-snapshot semantic oracles. Run alongside the V3 suite."""
from collections import Counter, defaultdict
from itertools import product
import random
import numpy as np
import pytest
from test_wadc_oracle import DROP,item,front,exact_dp,check_cells,Index,wi
from vw_decoupled_index import VWDecoupledIndex, MODES
from vw_kernels import align_coords,check_coords


def make(fs,mode='WB-VW',K=4,B=16,**kw):
    return VWDecoupledIndex(fs,K,B,mode=mode,persistence=kw.pop('persistence','all'),
                            threads=kw.pop('threads',2),**kw)


def verify(x,fs):
    ref=Index(fs,x.K,x.B,threads=x.threads,mode=x.mode,ppm=x.ppm,block=x.block,persistence='all')
    plans=[]
    for i,n in enumerate(x.nodes):
        check_coords(n.table)
        keys=[(int(k),int(b),-int(v)) for k,b,v in n.table]
        assert keys==sorted(set(keys))
        assert np.array_equal(n.table,ref.nodes[i].table)
        if not x.coupled:
            for attr in ('exact_ids','hashes','stable_ids','versions'):
                assert not hasattr(n,attr)
        if n.reps is not None:
            check_cells(x,n,ref)
        resolved=[]
        for j,row in enumerate(n.table):
            if n.children is None:
                w=n.leaf_witnesses[j]
                assert (*map(int,row),w) in fs[i]
            else:
                l,r=n.children
                assert type(l) is type(r) is int and l<i and r<i
                a,b=int(n.left_index[j]),int(n.right_index[j])
                assert 0<=a<len(plans[l]) and 0<=b<len(plans[r])
                assert np.array_equal(x.nodes[l].table[a]+x.nodes[r].table[b],row)
                wl,wr=plans[l][a],plans[r][b]
                assert wl.keys().isdisjoint(wr)
                w={**wl,**wr}
            resolved.append(w)
        plans.append(resolved)
    catalog={(task,opt):i for i,f in enumerate(fs) for *_,w in f for task,opt in w.items()}
    exact=exact_dp(fs,x.K,x.B)
    root=x.nodes[-1]
    for k,b in np.ndindex(exact.shape):
        v,w,e=x.query(k,b)
        assert e==x.witness_epoch and x.query_value(k,b)==(v,e)
        pos=x._query_index(root,k,b)
        assert w==plans[-1][pos]
        tasks=defaultdict(dict)
        used=Counter()
        cost=value=0
        for task,opt in w.items():
            owner=catalog[task,opt]
            res,c,u=opt
            used[owner,res]+=1
            assert used[owner,res]<=1
            tasks[owner][task]=opt
            cost+=c
            value+=u
        for owner,plan in tasks.items():
            assert any(z[3]==plan for z in fs[owner])
        assert len(w)<=k and cost<=b and value==v
        assert (len(w),cost,value)==tuple(root.table[pos])
        assert v==ref.query(k,b)[0] and v<=exact[k,b]
        assert 1_000_000*v >= (1_000_000-x.ppm)*exact[k,b]


def test_unique_and_sorted():
    fs=[front(i)+[item(f't{i}',2,4,'tie')] for i in range(5)]
    x=make(fs)
    verify(x,fs)
    a=np.array([(0,0,0),(1,1,4),(1,1,3)],np.int32)
    assert align_coords(a,a)[3]
    for bad in (a[::-1].copy(),a[[0,2,1]],a[[0,1,1]]):
        for args in ((bad,a),(a,bad)):
            with pytest.raises(ValueError):
                align_coords(*args)


@pytest.mark.parametrize('mode',['NB-VW','WB-VW'])
def test_leaf_witness_only(mode):
    fs=[front(i) for i in range(8)]
    x=make(fs,mode)
    old=x.nodes.copy()
    for i in range(8):
        fs[i]=[DROP]+[item(f'new{i}',j,2*j,'fresh') for j in range(1,5)]
    s=x.update(dict(enumerate(fs)))
    assert (x.witness_epoch,s.changed_leaves,s.early_stops,s.affected_value_nodes)==(1,8,8,0)
    assert all(a is b for a,b in zip(x.nodes[8:],old[8:]))
    verify(x,fs)


@pytest.mark.parametrize('mode',['NB-VW','WB-VW'])
def test_all_internal_executable_links_change(mode):
    fs=[front(0)]+[[DROP] for _ in range(7)]
    x=make(fs,mode)
    old=x.nodes.copy()
    fs[0],fs[1]=[DROP],front(1)
    s=x.update({0:fs[0],1:fs[1]})
    a,b=old[8],x.nodes[8]
    assert a is not b and np.array_equal(a.table,b.table)
    # The mandatory empty plan has only one possible (0,0) link in either snapshot.
    assert (a.left_index[0],a.right_index[0])==(b.left_index[0],b.right_index[0])==(0,0)
    assert len(a.table)>1 and np.all(a.left_index[1:]!=b.left_index[1:])
    assert np.all(a.right_index[1:]!=b.right_index[1:])
    assert s.affected_value_nodes==1 and s.early_stops==1
    assert x.nodes[12] is old[12] and x.nodes[-1] is old[-1]
    assert set(x.query(1,4)[1])=={'t1'}
    verify(x,fs)


def test_child_changes_parent_stops():
    fs=[[DROP,item('x',2,7)],[DROP,item('y',2,7)]]+[[DROP] for _ in range(6)]
    x=make(fs,K=1)
    old=x.nodes.copy()
    winner=next(iter(x.query(1,2)[1]))
    i=int(winner=='y')
    fs[i]=[DROP,item('weak',3,1)]
    s=x.update({i:fs[i]})
    assert not np.array_equal(old[i].table,x.nodes[i].table)
    assert s.affected_value_nodes==1 and old[8] is not x.nodes[8]
    assert np.array_equal(old[8].table,x.nodes[8].table)
    assert not np.array_equal(old[8].left_index,x.nodes[8].left_index)
    assert x.nodes[12] is old[12] and x.nodes[-1] is old[-1]
    assert winner not in x.query(1,2)[1]
    verify(x,fs)


def test_cross_leaf_migration():
    fs=[[DROP,item('move',1,8,'A')],[DROP],[DROP,item('other',1,8,'B')],[DROP]]
    x=make(fs,cache=True)
    verify(x,fs)
    fs[0],fs[2]=[DROP,item('other',1,8,'A')],[DROP,item('move',1,8,'B')]
    assert x.update({0:fs[0],2:fs[2]}).affected_value_nodes==0
    assert x.query(2,2)[1]['move'][0]=='B'
    verify(x,fs)
    fs[2],fs[1]=[DROP],[DROP,item('move',1,9,'C')]
    x.update({1:fs[1],2:fs[2]})
    verify(x,fs)


@pytest.mark.parametrize('axis',[0,1])
def test_partial_shift_and_kept_witness(axis):
    fs=[[DROP],[DROP]]
    fs[axis]=[DROP,item('gone',1,1),item('old',3,6),item('last',5,9)]
    x=make(fs,tau=1)
    a=x.nodes[axis].table
    fs[axis]=[DROP,item('new',3,6),item('last',5,9),item('extra',6,12)]
    s=x.update({axis:fs[axis]})
    m,add,keep,same=align_coords(a,x.nodes[axis].table)
    assert m.dtype==keep.dtype==add.dtype==np.int32
    assert (m.tolist(),add.tolist(),keep.tolist(),same)==([0,-1,1,2],[3],[0,1,2],False)
    assert s.diff_rows and not s.full_fallback_rows and s.fallback_scan_rows
    assert set(x.query(1,3)[1])=={'new'}
    verify(x,fs)
    fs[axis]=[DROP,item('early',1,1),item('newer',3,6),item('last',5,9)]
    x.update({axis:fs[axis]})
    verify(x,fs)


def test_cache_epoch():
    fs=[front(0),[DROP]]
    x=make(fs,cache=True)
    assert x.query_value(1,1)==(2,0)
    x.query(1,1)[1].clear()
    assert x.query(1,1)[1] and (1,1,0) in x.witness_cache
    x.update({})
    assert x.witness_epoch==0 and x.witness_cache
    fs[0]=[DROP]+[item('updated',j,2*j) for j in range(1,5)]
    x.update({0:fs[0]})
    assert x.witness_epoch==1 and not x.witness_cache and x.value_cache=={(1,1):2}
    assert x.query(1,1)==(2,{'updated':('a',1,2)},1)
    verify(x,fs)
    fs[0]=[DROP]
    x.update({0:fs[0]})
    assert not x.value_cache and not x.witness_cache
    verify(x,fs)


@pytest.mark.parametrize('mode',['WB-VW','WB-Coupled'])
def test_bilateral_and_revival(mode):
    l1,l3=item('l1',0,50),item('l3',5,51)
    r1=item('r1',0,50)
    r2=(2,10,100,{'r2a':('u',5,50),'r2b':('v',5,50)})
    old=[[DROP,l1,l3],[DROP,r1,r2]]
    fs=[[DROP,l3],[DROP,r1,r2,item('r3',11,65)]]
    x=make(old,mode,tau=1,tau_bilateral=2,ppm=21000)
    assert x.update(dict(enumerate(fs))).bilateral_two_step==1
    assert x.representative_cells()[2,int(x.universal_edges.searchsorted(100,side='right'))]==(5,101)
    verify(x,fs)
    old=[[DROP,item('l',1,2)],[DROP,item('r',3,7),item('s',8,10)]]
    fs=[old[0]+[item('added',4,5)],[DROP,old[1][-1]]]
    mid=make([fs[0],old[1]],mode)
    assert (4,5) in mid.representative_cells().values()
    assert (1,4,5) not in map(tuple,mid.nodes[-1].table)
    x=make(old,mode,tau=1,tau_bilateral=2)
    s=x.update(dict(enumerate(fs)))
    assert s.bilateral_two_step==1 and not s.full_fallback_rows and x.query(1,4)[0]==5
    verify(x,fs)


@pytest.mark.parametrize('mode',MODES)
def test_30_epochs_all_budgets(mode):
    rng=random.Random(7721)
    fs=[front(i,4,160+i) for i in range(9)]
    x=make(fs,mode,K=6,B=13,ppm=120000,tau=1,tau_bilateral=2,threads=6)
    verify(x,fs)
    for epoch in range(1,31):
        changes={}
        for i in rng.sample(range(9),rng.randint(1,4)):
            fs[i]=changes[i]=front(i,rng.randint(1,6),rng.randint(70,300))
        x.update(changes)
        assert x.witness_epoch==epoch
        verify(x,fs)


def test_growth_shrink_fallback_cartesian_collision():
    fs=[front(i) for i in range(4)]
    wi.set_force_hash_override(3)
    try:
        for mode in ('WB-VW','WB-Coupled'):
            cur=fs.copy()
            x=make(cur,mode,K=5,tau=0,ppm=0)
            for f in ([DROP,(2,2,12,{'x':('a',1,6),'y':('b',1,6)})],[DROP],front(0)):
                cur[0]=f
                s=x.update({0:f})
                assert s.full_fallback_rows or s.diff_rows
                verify(x,cur)
                feasible=[tuple(sum(col) for col in zip(*(z[:3] for z in opt))) for opt in product(*cur)]
                for k,b in np.ndindex((6,17)):
                    assert x.query_value(k,b)[0]==max(v for a,c,v in feasible if a<=k and c<=b)
    finally:
        wi.clear_force_hash_override()
