"""Frozen pilot inputs, exact response surface, and reusable native HiGHS model."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key] = '1'
import sys
sys.dont_write_bytecode = True
from pathlib import Path
ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
sys.path.insert(0, str(ROOT/'vendor'))
sys.path.insert(0, str(BASE/'v7'/'experiments'))
import json, math, random, hashlib, time, struct, statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import numpy as np
import scipy
from scipy.sparse import coo_matrix
import highspy
from sgp4.api import Satrec, jday
from solver import Instance, decomposition, component_order, checked, greedy
from prepare_inputs import surviving_paths

EXP=ROOT/'experiments'
EXP.mkdir(exist_ok=True)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8')
    tmp.replace(path)
def progress(s):
    line=f"- {datetime.now().astimezone().isoformat(timespec='seconds')} {s}"
    with (ROOT/'PROGRESS.md').open('a',encoding='utf-8') as f:f.write('\n'+line+'\n')
    print(line,flush=True)

class PilotInstance(Instance):
    def cost(self,p,r): return 4+3*len(r)

def dump(inst):
    return dict(label=inst.label,routes=inst.routes,weights=inst.weights,rho=inst.rho,
                old=inst.old,contacts=inst.contacts,meta=inst.meta,costs=None)
def restore(d):
    return PilotInstance(d['label'],{p:tuple(tuple(r) for r in rs) for p,rs in d['routes'].items()},
                         d['weights'],d['rho'],{p:tuple(r) for p,r in d['old'].items()},d['contacts'],d['meta'])

def geometry(index):
    path=EXP/f'geometry_{index}.json'
    if path.exists(): return load(path)
    t0=time.perf_counter()
    origins=['2026-11-18T02:00:00+00:00','2026-11-20T06:00:00+00:00','2026-11-22T10:00:00+00:00']
    origin=datetime.fromisoformat(origins[index])
    prov=load(BASE/'v7/experiments/inputs/provenance_g14.json')
    selected=prov['selected_norad']
    tle=BASE/'v7/experiments/inputs/oneweb_snapshot.tle'
    lines=tle.read_text(encoding='utf-8').splitlines();sats={}
    for j,line in enumerate(lines):
        if line.startswith('1 ') and j+1<len(lines) and lines[j+1].startswith('2 '):
            sat=Satrec.twoline2rv(line,lines[j+1]);sats[sat.satnum]=sat
    times=[origin+timedelta(seconds=5*j) for j in range(193)]
    jdfr=[jday(t.year,t.month,t.day,t.hour,t.minute,t.second) for t in times]
    jd,fr=[np.ascontiguousarray(a) for a in np.array(jdfr).T]
    coords=[]
    for norad in selected:
        err,pos,_=sats[norad].sgp4_array(jd,fr)
        assert not np.any(err),(norad,err)
        coords.append(pos)
    pos=np.array(coords).transpose(1,0,2)
    ai,bi=np.triu_indices(64,1)
    a,b=pos[:,ai,:],pos[:,bi,:];delta=b-a
    d2=np.sum(delta*delta,axis=2)
    fraction=np.clip(-np.sum(a*delta,axis=2)/d2,0,1)
    near=a+fraction[:,:,None]*delta
    ok=(d2<=5000**2)&(np.sum(near*near,axis=2)>=6478.137**2)
    slots=ok[0:192:2]&ok[1:193:2]&ok[2:194:2]
    runstart=np.zeros(len(ai),dtype=int)
    eligible=np.zeros_like(slots)
    for t in range(96):
        if t==0:runstart[:]=0
        else:runstart=np.where(slots[t]&~slots[t-1],t,runstart)
        eligible[t]=slots[t]&(t>=runstart+1)
    contacts={};trace=[];cursor=-1
    for period in range(48):
        t=period*2
        available=np.flatnonzero(eligible[t]&eligible[t+1]).tolist()
        ordered=[e for e in available if e>cursor]+[e for e in available if e<=cursor]
        used=Counter();picked=[]
        for e in ordered:
            u,v=int(ai[e]),int(bi[e])
            if used[u]>=2 or used[v]>=2:continue
            used[u]+=1;used[v]+=1;picked.append(e)
            if len(picked)==1:cursor=e
            if (period+e)%2:u,v=v,u
            eid=f'e{len(contacts):04d}'
            contacts[eid]=dict(id=eid,u=f's{u:02d}',v=f's{v:02d}',t=t+1,capacity=4,geometry_edge=e)
        trace.append(dict(period=period,picked=picked))
    out=dict(index=index,origin_utc=origins[index],frame='TEME km (rotation-invariant ISL geometry)',
             selected_norad=selected,tle_sha256=sha(tle),positions_km=pos.tolist(),
             contacts=contacts,schedule_trace=trace,wall_seconds=time.perf_counter()-t0)
    save(path,out);progress(f'已完成 geometry {index}：{len(contacts)} 接触；下一步独立业务生成。')
    return out

def build_case(g,seed,offered,fault_index):
    label=f'g{g}_s{seed}_o{offered}_f{fault_index}'
    path=EXP/f'input_{label}.json'
    if path.exists():return load(path)
    start=time.perf_counter();geo=geometry(g);c=geo['contacts']
    nodes,tau=(['s00'],16) if fault_index==0 else (['s16','s32'],32)
    window=[tau,tau+23]
    rng=random.Random(seed+10000*g+100000*fault_index)
    requests=[]
    for j in range(offered):
        src=j%64;dst=rng.randrange(63);dst+=dst>=src
        rel=tau+rng.choice([2,10,18]);ddl=min(95,rel+rng.choice([32,48]))
        requests.append(dict(id=f'p{j:05d}',source=f's{src:02d}',destination=f's{dst:02d}',
                             release=rel,deadline=ddl,weight=rng.choice([1,2,4,8])))
    remaining={e:v['capacity'] for e,v in c.items()};admitted=[];dropped=0
    for p in sorted(requests,key=lambda p:(p['deadline'],p['id'])):
        opts=surviving_paths(p,c,remaining,set(),tau+1,limit=4,max_hops=6)
        if not opts:dropped+=1;continue
        r=opts[0]
        for e in r:remaining[e]-=1
        admitted.append(dict(**p,old_route=r))
    failed={e for e,v in c.items() if tau<=v['t']<=window[1] and (v['u'] in nodes or v['v'] in nodes)}
    affected=[p for p in admitted if set(p['old_route'])&failed];ids={p['id'] for p in affected}
    warm=Counter(e for p in admitted if p['id'] not in ids for e in p['old_route'])
    rho={e:v['capacity']-warm[e] for e,v in c.items() if e not in failed}
    allroutes={p['id']:surviving_paths(p,c,rho,failed,tau+1,limit=48,max_hops=8) for p in affected}
    hop_expanded={}
    if seed==710 and offered==1024:
        for p in affected:
            extra=surviving_paths(p,c,rho,failed,tau+1,limit=48,max_hops=12)
            hop_expanded[p['id']]=sorted(set(map(tuple,allroutes[p['id']]))|set(extra),key=lambda r:(len(r),r))
    out=dict(label=label,geometry_index=g,seed=seed,offered=offered,fault_index=fault_index,
             contacts=c,requests=requests,admitted=admitted,affected_ids=sorted(ids),routes48=allroutes,
             hop_expanded=hop_expanded,rho=rho,failed_contacts=sorted(failed),nodes=nodes,
             window=window,tau=tau,activation=tau+1,dropped_nominal=dropped,
             occupancy=sum(warm.values())/sum(v['capacity'] for e,v in c.items() if e not in failed),
             nominal_occupancy=sum(len(p['old_route']) for p in admitted)/(4*len(c)),
             input_seconds=time.perf_counter()-start,geometry_sha256=sha(EXP/f'geometry_{g}.json'))
    save(path,out);progress(f'已完成 {label} 输入：接纳{len(admitted)}，受影响{len(affected)}；下一步求解。')
    return out

def instance(case,pool=48,expanded=False):
    packets={p['id']:p for p in case['admitted'] if p['id'] in set(case['affected_ids'])}
    routes=case['hop_expanded'] if expanded else {p:rs[:pool] for p,rs in case['routes48'].items()}
    meta=dict(recovery_epoch=case['tau'],activation_epoch=case['activation'],failed_contacts=case['failed_contacts'],
              source_case=case['label'],pool=pool,max_hops=12 if expanded else 8)
    return PilotInstance(case['label'],{p:tuple(tuple(r) for r in routes[p]) for p in packets},
                         {p:v['weight'] for p,v in packets.items()},case['rho'],
                         {p:tuple(v['old_route']) for p,v in packets.items()},case['contacts'],meta)

class ReusableMILP:
    def __init__(self,inst):
        start=time.perf_counter();self.inst=inst;self.vars=[];rows=[];lo=[];hi=[];users=defaultdict(list)
        for p in inst.pids:
            ids=[]
            for r in inst.routes[p]:
                j=len(self.vars);self.vars.append((p,r));ids.append(j)
                for e in r:users[e].append(j)
            if ids:rows.append([(j,1) for j in ids]);lo.append(-np.inf);hi.append(1)
        for e in sorted(users):rows.append([(j,1) for j in users[e]]);lo.append(-np.inf);hi.append(inst.rho[e])
        self.krow=len(rows);rows.append([(j,1) for j in range(len(self.vars))]);lo.append(-np.inf);hi.append(len(inst.pids))
        self.brow=len(rows);rows.append([(j,inst.cost(p,r)) for j,(p,r) in enumerate(self.vars)]);lo.append(-np.inf);hi.append(10**9)
        self.h=highspy.Highs();self.h.setOptionValue('output_flag',False)
        for k,v in [('threads',1),('random_seed',0),('mip_rel_gap',0.0),('mip_abs_gap',0.0),('time_limit',10.0)]:self.h.setOptionValue(k,v)
        n=len(self.vars);self.n=n;self.previous=None
        if n:
            self.h.addVars(n,np.zeros(n),np.ones(n))
            ix=np.arange(n,dtype=np.int32)
            self.h.changeColsCost(n,ix,-np.array([inst.weights[p] for p,r in self.vars],dtype=float))
            self.h.changeColsIntegrality(n,ix,np.ones(n,dtype=np.uint8))
            rr=[];cc=[];vv=[]
            for i,row in enumerate(rows):
                for j,v in row:rr.append(i);cc.append(j);vv.append(v)
            mat=coo_matrix((vv,(rr,cc)),shape=(len(rows),n)).tocsr()
            self.h.addRows(len(rows),np.array(lo),np.array(hi,dtype=float),len(vv),mat.indptr.astype(np.int32),mat.indices.astype(np.int32),mat.data.astype(float))
        self.build_ms=(time.perf_counter()-start)*1000
    def solve(self,K,B,limit=10.0,warm=True):
        start=time.perf_counter();submission='not_applicable'
        if not self.n:
            return dict(**checked(self.inst,{},K,B),status='optimal_empty',optimal=True,dual_bound=0.0,mip_gap=0.0,
                        time_ms=(time.perf_counter()-start)*1000,start_submission=submission,start_nonzero=0,n_vars=0)
        self.h.setOptionValue('time_limit',limit)
        self.h.changeRowsBounds(2,np.array([self.krow,self.brow],dtype=np.int32),np.array([-np.inf,-np.inf]),np.array([K,B],dtype=float))
        start_nz=0
        if warm and self.previous is not None:
            # Construct an actually feasible start by retaining compatible old choices.
            a={};load_e=Counter();kb=0;bb=0
            for p,r in sorted(self.previous.items(),key=lambda pr:(-self.inst.weights[pr[0]],self.inst.cost(*pr),pr[0])):
                q=self.inst.cost(p,r)
                if kb+1<=K and bb+q<=B and all(load_e[e]<self.inst.rho[e] for e in r):
                    a[p]=r;load_e.update(r);kb+=1;bb+=q
            vec=np.array([float(a.get(p)==r) for p,r in self.vars]);start_nz=int(vec.sum())
            submission=str(self.h.setSolution(self.n,np.arange(self.n,dtype=np.int32),vec))
        self.h.run();status=self.h.getModelStatus();info=self.h.getInfo();sol=self.h.getSolution()
        assignment={}
        if sol.value_valid:
            assignment={p:r for (p,r),x in zip(self.vars,sol.col_value) if x>0.5}
        # A zero incumbent is feasible even if a tight time limit found no incumbent.
        out=checked(self.inst,assignment,K,B);self.previous=assignment
        bound=-float(info.mip_dual_bound)
        if not math.isfinite(bound):bound=None
        gap=float(info.mip_gap)
        if not math.isfinite(gap):gap=None
        out.update(status=str(status),optimal=status==highspy.HighsModelStatus.kOptimal,
                   dual_bound=bound,mip_gap=gap,time_ms=(time.perf_counter()-start)*1000,
                   start_submission=submission,start_nonzero=start_nz,n_vars=self.n,
                   mip_nodes=int(info.mip_node_count))
        return out

def best_greedy_local(inst,K,B):
    start=time.perf_counter();a=greedy(inst,K,B,False);b=greedy(inst,K,B,True)
    best=max([a,b],key=lambda o:o['value'])
    selected={p:tuple(r) for p,r in best['assignment'].items()}
    pairs=sorted([(p,r) for p in inst.pids for r in inst.routes[p]],
                 key=lambda pr:(-inst.weights[pr[0]]/inst.cost(*pr),-inst.weights[pr[0]],pr[0],pr[1]))
    trials=0
    for remove in sorted(selected):
        candidate={p:r for p,r in selected.items() if p!=remove};loads=Counter(e for r in candidate.values() for e in r)
        bk=sum(inst.cost(p,r) for p,r in candidate.items())
        for p,r in pairs:
            if p in candidate or len(candidate)>=K:continue
            q=inst.cost(p,r)
            if bk+q<=B and all(loads[e]<inst.rho[e] for e in r):candidate[p]=r;loads.update(r);bk+=q
        out=checked(inst,candidate,K,B);trials+=1
        if out['value']>best['value']:best=out
    return dict(weight_greedy=a,efficiency_greedy=b,local=best,time_ms=(time.perf_counter()-start)*1000,trials=trials)

class Guard(RuntimeError): pass

def exact_frontier(inst,comp,K,B,mode='active'):
    start=time.perf_counter();owner=Counter(e for p in comp for e in {e for r in inst.routes[p] for e in r})
    bott={e for e,n in owner.items() if n>inst.rho[e]};order=component_order(inst,comp,bott,'temporal')
    uses=[{e for r in inst.routes[p] for e in r} for p in order]
    past=[set()]
    for u in uses:past.append(past[-1]|u)
    future=[set() for _ in range(len(order)+1)]
    for j in range(len(order)-1,-1,-1):future[j]=future[j+1]|uses[j]
    boundary=[tuple(sorted(bott&past[j]&future[j])) for j in range(len(order)+1)]
    if mode=='full':boundary=[tuple(sorted(bott))]*len(order)+[()]
    previous=boundary[0];states=[(0,0,0,(0,)*len(previous),())];peak=1;generated_total=0
    for j,p in enumerate(order,1):
        if time.perf_counter()-start>2:raise Guard('component_time_2s')
        active=boundary[j];loc={e:i for i,e in enumerate(previous)};gen={}
        options=sorted(inst.routes[p],key=lambda r:(inst.cost(p,r),r))
        for k,b,v,sig,choices in states:
            for idx,r in [(-1,None)]+list(enumerate(options)):
                kn=k+(r is not None);bn=b+(inst.cost(p,r) if r else 0)
                if kn>K or bn>B:continue
                if r and any(sig[loc[e]]+1>inst.rho[e] for e in r if e in loc):continue
                sn=tuple((sig[loc[e]] if e in loc else 0)+int(bool(r) and e in r) for e in active)
                vn=v+(inst.weights[p] if r else 0);key=(kn,bn,sn)
                old=gen.get(key)
                if old is None or vn>old[2]:gen[key]=(kn,bn,vn,sn,choices+(idx,))
            if len(gen)>30000:raise Guard('generated_30000')
            if time.perf_counter()-start>2:raise Guard('component_time_2s')
        groups=defaultdict(list)
        for s in gen.values():groups[s[3]].append(s)
        nxt=[]
        for sig,ss in groups.items():
            # O(m*K) dominance via a Fenwick prefix-max index on B after sorting K.
            ss.sort(key=lambda s:(s[0],s[1],-s[2]))
            tree=[-1]*(B+2)
            for s in ss:
                idx=s[1]+1;best=-1
                while idx:best=max(best,tree[idx]);idx-=idx&-idx
                if best>=s[2]:continue
                nxt.append(s);idx=s[1]+1
                while idx<len(tree):tree[idx]=max(tree[idx],s[2]);idx+=idx&-idx
        generated_total+=len(gen);states=nxt;previous=active;peak=max(peak,len(states))
        if len(states)>6000:raise Guard('states_6000')
    frontier=[]
    for k,b,v,sig,choices in states:
        assignment={}
        for p,idx in zip(order,choices):
            if idx>=0:assignment[p]=sorted(inst.routes[p],key=lambda r:(inst.cost(p,r),r))[idx]
        assert checked(inst,assignment,K,B)['value']==v
        frontier.append((k,b,v,assignment))
    diag=dict(component_size=len(comp),mode=mode,frontier_size=len(frontier),peak_states=peak,
              generated_states=generated_total,max_beta=max(len(bott&past[j]&future[j]) for j in range(len(order)+1)),
              n_bottlenecks=len(bott),time_ms=(time.perf_counter()-start)*1000)
    return frontier,diag

def response_surface(inst,K,B,mode='active'):
    start=time.perf_counter();comps=decomposition(inst);frontiers=[];diagnostics=[]
    for comp in comps:
        f,d=exact_frontier(inst,comp,K,B,mode);frontiers.append(f);diagnostics.append(d)
        if time.perf_counter()-start>8:raise Guard('instance_dp_8s')
    local_end=time.perf_counter();neg=-10**8
    dp=np.full((K+1,B+1),neg,dtype=np.int32);dp[0,0]=0;parents=[];reachable=[]
    for f in frontiers:
        new=np.full_like(dp,neg);parent=np.full(dp.shape,-1,dtype=np.int32)
        for idx,(ki,bi,vi,_) in enumerate(f):
            if ki>K or bi>B:continue
            before=dp[:K+1-ki,:B+1-bi]
            target=new[ki:,bi:];cand=before+vi;mask=(before>=0)&(cand>target)
            target[mask]=cand[mask];parent[ki:,bi:][mask]=idx
        dp=new;parents.append(parent);reachable.append(int(np.count_nonzero(dp>=0)))
        if time.perf_counter()-start>8:raise Guard('instance_dp_8s')
    # prefix-max values and exact resource cell for every <= budget query.
    vals=dp.copy();cell=np.arange(dp.size,dtype=np.int32).reshape(dp.shape)
    for k in range(1,K+1):
        mask=vals[k-1]>vals[k];vals[k,mask]=vals[k-1,mask];cell[k,mask]=cell[k-1,mask]
    for b in range(1,B+1):
        mask=vals[:,b-1]>vals[:,b];vals[mask,b]=vals[mask,b-1];cell[mask,b]=cell[mask,b-1]
    pre_end=time.perf_counter()
    diag=dict(mode=mode,n_components=len(comps),component_sizes=list(map(len,comps)),
              max_beta=max([d['max_beta'] for d in diagnostics] or [0]),
              peak_states=max([d['peak_states'] for d in diagnostics] or [0]),
              local_frontiers=diagnostics,reachable_cells=reachable,
              local_ms=(local_end-start)*1000,global_ms=(pre_end-local_end)*1000,
              precompute_ms=(pre_end-start)*1000,
              value_and_parent_bytes=vals.nbytes+cell.nbytes+sum(p.nbytes for p in parents))
    return (vals,cell,frontiers,parents),diag

def surface_query(inst,surface,K,B):
    vals,cell,fs,parents=surface;t0=time.perf_counter();value=int(vals[K,B]);idx=int(cell[K,B]);k,b=divmod(idx,vals.shape[1]);t1=time.perf_counter()
    assignment={}
    for f,par in zip(reversed(fs),reversed(parents)):
        fi=int(par[k,b]);assert fi>=0
        ki,bi,vi,a=f[fi];assignment.update(a);k-=ki;b-=bi
    assert k==b==0
    out=checked(inst,assignment,K,B);assert out['value']==value
    out.update(value_lookup_ms=(t1-t0)*1000,backtrack_check_ms=(time.perf_counter()-t1)*1000)
    return out

def replay(inst,out,K,B,activation):
    """Actual binary serialization; service speeds/windows remain explicit assumptions."""
    t0=time.perf_counter();messages=[];node_bytes=Counter()
    for p,r in sorted(out['assignment'].items()):
        flow=int(hashlib.sha256(p.encode()).hexdigest()[:8],16)
        # 8 32-bit words, followed by 6 words per contact, all network byte order.
        blob=struct.pack('!8I',0x50494C54,1,flow,int(inst.meta['recovery_epoch']),activation,len(r),0,0)
        for e in r:
            c=inst.contacts[e];u=int(c['u'][1:]);v=int(c['v'][1:]);eid=int(hashlib.sha256(e.encode()).hexdigest()[:8],16)
            hop=struct.pack('!6I',eid,u,v,c['t'],1,activation);blob+=hop;node_bytes[c['u']]+=len(hop)
        messages.append(dict(flow=p,bytes=len(blob),hex=blob.hex()))
    elapsed=(time.perf_counter()-t0)*1000;total=sum(m['bytes'] for m in messages)
    assert total==8*out['B'] and len(messages)==out['K']
    # Nominal 64kbps shared serial service in a 10 s configuration epoch.
    shared_seconds=total/8000;pernode_uniform={n:v/8000 for n,v in node_bytes.items()}
    # An explicit adversarial local-window case: each targeted node has 16 B service.
    skew_violations=[n for n,v in node_bytes.items() if v>16]
    return dict(messages=messages,transaction_count=len(messages),total_bytes=total,
                serialize_ms=elapsed,shared_rate_bps=64000,window_seconds=10,
                shared_complete_seconds=shared_seconds,shared_before_activation=shared_seconds<=10,
                per_node_bytes=dict(node_bytes),uniform_per_node_seconds=pernode_uniform,
                skew_per_node_window_bytes=16,skew_violating_nodes=skew_violations,
                global_budget_passes=out['K']<=K and out['B']<=B,
                interpretation='synthetic service assumptions; local 16B window is counterexample, not an operational measurement')
