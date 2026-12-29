"""Worker code imported only after the requested worker environment is set."""
import gc
import threading
import psutil
import numpy as np
from cloud_common import *
from vw_decoupled_index import VWDecoupledIndex as Index
from per_query_fptas import PerQueryFPTAS, MemoizedPerQueryFPTAS
from cloud_exact import ExactDP
from phase2_parallel import ParallelSearch
import local_reference as local


def prewarm(p,wb=True):
    local.local_grid(1,1,2,*[np.array(x,np.int32) for x in ([0,1],[1],[1],[[0]],[1],[1])])
    fs = [[(0,0,0,{}),(1,1,4,{str(i):('a',)}),(1,2,7,{str(i):('b',)})] for i in range(4)]
    for mode in [VW,CO]+([WB] if wb else []):
        x = Index(fs,4,20,threads=p,mode=mode,persistence='all',tau_bilateral=2.)
        x.update({0:fs[0][:-1]})
        x.update({1:fs[1][:-1],2:fs[2][:-1]})
        x.query(2,4)
        x.query_value(2,4)
    ParallelSearch(fs,'dual_warm',p).query(2,4)
    for test in (fs,[fs[0]*100]):
        ExactDP(test,4,20).query(1,4)
    PerQueryFPTAS(fs,threads=p).query(2,4)
    if wb:
        from wadc_kernels import SparseReps
        from vw_kernels import scheduled_diff
        import static_reference as st
        a=np.array([[0,0,0]],np.int32)
        ix=np.array([0],np.int32)
        ls=st.offsets(a,0)
        ends=st.run_end(a)
        order,bounds=st.assigned_rows(st.estimate_rows(ls,ls,0),p,True)
        for nl in (1,70000):
            for nr in (1,70000):
                csr=SparseReps.from_dense(np.zeros((1,1,4),np.int32),None,nl,nr)
                scheduled_diff(a,a,ls,ls,ends,ends,0,ix,np.array([1],np.int64),0,order,bounds,
                               csr.kernel_args()[:6],0,ix,ix,ix[:0],a,a[:0],ls,st.offsets(a[:0],0),
                               ends,ends[:0],.35,1.)
    gc.collect()


def rss():
    z = dict(rss=psutil.Process().memory_info().rss,VmHWM=None,ru_maxrss=None)
    if sys.platform.startswith('linux'):
        import resource
        hwm = next(line for line in Path('/proc/self/status').read_text().splitlines()
                   if line.startswith('VmHWM:'))
        z.update(VmHWM=int(hwm.split()[1])*1024,ru_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    return z


class Meter:
    def __init__(self):
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.reset = False
        if sys.platform.startswith('linux'):
            try:
                Path('/proc/self/clear_refs').write_text('5\n')
                self.reset = True
            except OSError:
                pass
        self.peak = self.process.memory_info().rss
        self.thread = threading.Thread(target=self.sample,daemon=True)
        self.thread.start()

    def sample(self):
        while not self.stop.wait(.005):
            self.peak = max(self.peak,self.process.memory_info().rss)

    def finish(self):
        self.stop.set()
        self.thread.join()
        z = rss()
        return dict(**z,sampled_peak=max(z['rss'],self.peak),hwm_reset=self.reset)


def tree(fronts,ds,mode,p):
    x = Index(fronts,ds['K'],ds['B'],mode=mode,threads=p,ppm=50000,cache=False,
              block=2 if ds['name'] in ('Corr120','Corr160') else 4,
              persistence='top3',backups=1,tau=.35,tau_bilateral=.40)
    assert x.height==1+int(x.depth[x.root_id])
    return x


def digest(x):
    return hashlib.sha256(x.nodes[-1].table.tobytes()).hexdigest()


def timed(fn,requests,*,solver=None):
    times,answers = [],[]
    solved = []
    for key in requests:
        if solver is not None:
            before = solver.solves
        start = now()
        result = fn(*key)
        dt = now()-start
        times.append(dt)
        answers.append(result)
        if solver is not None:
            delta = solver.solves-before
            assert delta in (0,1)
            solved.append(bool(delta))
    if solver is not None:
        return times,answers,solved
    return times,answers


def checked(inst,req,answers,x=None):
    values,ns = [],[]
    for key,ans in zip(req,answers,strict=True):
        t = now()
        v = audit(inst,key,ans,x)
        ns.append(now()-t)
        values.append(int(v))
    return values,ns


def e2e(x,fronts,inst,f,epoch,models,p,smoke,dirty,rep):
    out = {}
    # Independent integer reference. No oracle or audit in any service timer.
    opt = ExactDP(fronts,f['selected'],f['bound'],trace=False)
    orders = list(queries(f['selected'],f['bound'],1001+epoch).items())
    rot = (rep+epoch)%4
    for label,req in orders[rot:]+orders[:rot]:
        if smoke:
            req = req[:8]
        setup = hits = 0
        if x is None:
            if dirty:
                t = now()
                models[label] = (ParallelSearch(fronts,'dual_warm',p),{})
                setup = now()-t
            model,cache = models[label]
            def memo(k,b):
                nonlocal hits
                key = k,b
                if key not in cache:
                    cache[key] = model.query(*key)
                else:
                    hits += 1
                return cache[key]
            fn = memo
        else:
            fn = x.query
        ns,answers = timed(fn,req)
        vals,audits = checked(inst,req,answers,x)
        exact = [opt.value(*key) for key in req]
        gaps = [gap(v,o) for v,o in zip(vals,exact)]
        if x is not None:
            assert max(gaps)<=5
        out[label] = dict(setup=setup,hits=hits,ns=ns,audit_ns=sum(audits),values=vals,
                          exact=exact,max_gap=max(gaps),seed=1001+epoch)
    return out


def latency(x,inst,orders,offset):
    out = {}
    names = ['monotone','random','jump']
    for label in names[offset%3:]+names[:offset%3]:
        req = orders[label]
        paths = [('value',x.query_value),('full',x.query)]
        z = {}
        for path,fn in paths[::(-1 if offset%2 else 1)]:
            z[path],ans = timed(fn,req)
            if path=='full':
                full = ans
            else:
                vals = [v for v,e in ans if e==x.witness_epoch]
        values,z['audit'] = checked(inst,req,full,x)
        assert values==vals
        out[label] = z
    return out


def dynamic(job):
    mode,p,series,suite = (job[k] for k in ('mode','p','series','suite'))
    smoke,rep = job['smoke'],job['rep']
    mem = suite=='A-Mem'
    x,models,rows = None,{},[]
    for epoch,(ds,inst,groups,f) in enumerate(snapshots(series,smoke)):
        ids = sorted(map(int,f['fronts']))
        fresh = not epoch or (mode in ('FS','FB') and bool(ids))
        event = 'build' if not epoch else 'true' if ids else 'empty'
        if mem:
            meter = Meter()
        t = now()
        if fresh:
            x = None
        changes = rebuild(inst,groups,ds,list(range(ds['M'])) if fresh else ids,p)
        local_ns = now()-t
        if fresh:
            fronts = [changes[i] for i in range(ds['M'])]
            if mode!=DUAL:
                x = tree(fronts,ds,mode,p)
        else:
            for i,front in changes.items():
                fronts[i] = front
            if x is not None:
                x.update(changes)
        update_ns = now()-t
        if mem:
            reading = meter.finish()
            if epoch==0:
                build = reading
            elif epoch==1:
                update = reading.copy()
            else:
                for k in ('sampled_peak','VmHWM','ru_maxrss'):
                    if reading[k] is not None:
                        update[k] = max(update[k],reading[k])
                update['hwm_reset'] &= reading['hwm_reset']
                update['rss'] = reading['rss']
        check_fronts(f,fronts)
        row = dict(epoch=epoch,event=event,d=len(ids) if epoch else 0,M=ds['M'],
                   local_ns=local_ns,update_ns=update_ns)
        if x is not None:
            key = ds['K'],ds['B']
            audit(inst,key,x.query(*key),x)
            s = x.stats
            row.update(root=digest(x),height=x.height,internal_joins=s.affected_value_nodes,
                       early_stops=s.early_stops,witness_epoch=x.witness_epoch,
                       **{k:getattr(s,k) for k in ('phase_a_ms','phase_b_ms','leaf_ms',
                            'align_ms','meta_ms','csr_ms','total_pair_work','diff_rows','full_fallback_rows')})
            if mem:
                row['os_memory'] = reading
                row['logical'] = x.memory_breakdown()
        if suite=='B':
            row['orders'] = e2e(x,fronts,inst,f,epoch,models,p,smoke,not epoch or bool(ids),rep)
        if suite=='D' and mode!=WB:
            if not epoch:
                orders = sweep(ds['K'],ds['B'],smoke)
            row['latency'] = latency(x,inst,orders,epoch+rep)
        rows.append(row)
    return dict(rows=rows,memory=dict(build=build,update=update) if mem else None)


def pq_memory_sample(grid,smoke=False):
    """Take one point per stride, forcing the joint maximum into its own bin."""
    assert len(grid)==1024
    stride = len(grid)//(8 if smoke else 64)
    sample = grid[::stride]
    peak = (max(k for k,b in grid),max(b for k,b in grid))
    sample[grid.index(peak)//stride] = peak
    return sample


def static(job):
    mode,p,smoke = job['mode'],job['p'],job['smoke']
    mem = job['suite']=='E-Mem'
    ds,inst,groups,f = next(snapshots(job['series'],smoke))
    fronts = list(rebuild(inst,groups,ds,list(range(ds['M'])),p).values())
    check_fronts(f,fronts)
    K,B = f.get('selected',ds['K']),f.get('bound',ds['B'])
    # The memory probe needs the full grid even in smoke mode.
    orders = sweep(K,B)
    q_full = 8 if smoke else 1024
    immutable = mode in ('FB',EX)
    if mem:
        names = ['zipf'] if mode==MPQ else ['row-serpentine']
    elif immutable:
        rot = job['rep']%len(ORDERS)
        names = ORDERS[rot:]+ORDERS[:rot]
    else:
        names = ['zipf','repeat'] if mode==MPQ else ['row-serpentine','random']

    rows = []
    for i,order in enumerate(names):
        req = (pq_memory_sample(orders[order],smoke) if mem and mode==PQ
               else orders[order][:q_full])
        # FB and Exact-DP share one read-only build within this repetition.
        # Each per-query solver starts with a fresh, order-local state.
        if i==0 or not immutable:
            if mem:
                meter = Meter()
            t = now()
            if mode=='FB':
                x = tree(fronts,ds,mode,p)
            elif mode==EX:
                x = ExactDP(fronts,ds['K'],ds['B'])
            else:
                cls = MemoizedPerQueryFPTAS if mode==MPQ else PerQueryFPTAS
                x = cls(fronts,threads=p,measure=mem)
            setup = now()-t
            if mem:
                build = meter.finish()
                meter = Meter()
        if immutable:
            ns,ans = timed(x.query,req)
            solved = None
        else:
            ns,ans,solved = timed(x.query,req,solver=x)
            assert sum(solved)==x.solves
        if mem:
            service = meter.finish()
        vals,audits = checked(inst,req,ans,x if mode=='FB' else None)
        row = dict(order=order,q=len(req),setup=setup,ns=ns,audit_ns_list=audits,
                   values=vals,solved=solved)
        if mode=='FB':
            row.update(root=digest(x),epoch=0)
        if mem:
            row['os_memory'] = service
            row['logical'] = x.memory_breakdown()
            if mode==PQ:
                row['sample_budgets'] = req
        rows.append(row)
        del ans
        if not immutable:
            del x
    return dict(rows=rows,memory=dict(build=build,service=service) if mem else None)


def execute(job):
    gc.collect()
    return static(job) if job['suite'].startswith('E') else dynamic(job)
