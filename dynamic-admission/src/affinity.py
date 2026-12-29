"""Linux placement. This module imports no numerical stack before pinning."""
import os
import platform
from pathlib import Path
import subprocess
import sys

ENV = dict(NUMBA_THREADING_LAYER='tbb', MKL_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', OMP_NUM_THREADS='1')


def output(*args):
    return subprocess.check_output(args, text=True,env=dict(os.environ,LC_ALL='C'))


def select(text,allowed,p):
    nodes = {}
    seen = set()
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        cpu, core, socket, node = map(int,line.split(','))
        if cpu not in allowed or (socket,core) in seen:
            continue
        if min(core,socket,node)<0:
            raise RuntimeError('unresolved CPU topology')
        seen.add((socket,core))
        nodes.setdefault(node,[]).append(dict(cpu=cpu,core=core,socket=socket,node=node))
    rows = [r for n in sorted(nodes,key=lambda x:(-len(nodes[x]),x)) for r in nodes[n]][:p]
    if len(rows)!=p:
        raise RuntimeError(f'need {p} distinct physical cores, found {len(rows)}')
    span = sorted({r['node'] for r in rows})
    policy = '--membind='+str(span[0]) if len(span)==1 else '--localalloc'
    return dict(cores=rows,nodes=span,policy=policy)


def host(smoke):
    if smoke:
        return dict(smoke=True,platform=platform.platform(),python=sys.executable)
    if not sys.platform.startswith('linux') or platform.machine()!='x86_64':
        raise RuntimeError('formal execution requires Linux x86_64')
    topo = output('lscpu','-p=CPU,CORE,SOCKET,NODE')
    allowed = sorted(os.sched_getaffinity(0))
    plans = {str(p):select(topo,allowed,p) for p in (1,4,16,32)}
    # Cross-check the guest topology independently using kernel sibling lists.
    siblings = {}
    for r in plans['32']['cores']:
        cpu = r['cpu']
        key = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text().strip()
        if key in siblings:
            raise RuntimeError('SMT siblings in worker set')
        siblings[key] = cpu
    return dict(smoke=False,lscpu=output('lscpu'),topology=topo,allowed=allowed,
                numa=output('numactl','--hardware'),uname=output('uname','-a'),
                meminfo=Path('/proc/meminfo').read_text(),plans=plans,siblings=siblings,
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def prefix(plan):
    return ['numactl','--physcpubind='+','.join(str(r['cpu']) for r in plan['cores']),plan['policy']]


def verify(p,plan):
    import numba as nb
    import numpy as np
    nb.set_num_threads(p)
    if nb.get_num_threads()!=p or nb.threading_layer()!='tbb':
        raise RuntimeError('Numba thread count / TBB mismatch')
    if plan is None:
        return dict(smoke=True,threads=p,policy='unbound',nodes=[])
    cpus = {r['cpu'] for r in plan['cores']}
    actual = sorted(os.sched_getaffinity(0))
    if set(actual)!=cpus or len({(r['socket'],r['core']) for r in plan['cores']})!=p:
        raise RuntimeError('wrong process affinity')
    import ctypes
    gettid = ctypes.CDLL(None).gettid
    gettid.argtypes = []
    gettid.restype = ctypes.c_int

    @nb.njit(parallel=True)
    def probe(tids,sink):
        for i in nb.prange(len(tids)):
            tids[i] = gettid()
            h = i+1.
            for j in range(4096):
                h = np.sqrt(h+j)
            sink[i] = h

    tids = np.empty(p*128,np.int64)
    probe(tids,np.empty(len(tids)))
    workers = {int(t):sorted(os.sched_getaffinity(int(t))) for t in set(tids)}
    if (p>1 and len(workers)<2) or any(set(a)!=cpus for a in workers.values()):
        raise RuntimeError(f'unverified TBB placement {workers}')
    # Include any inactive pool threads that did not pick up a probe chunk.
    masks = {}
    for task in Path('/proc/self/task').iterdir():
        try:
            mask = sorted(os.sched_getaffinity(int(task.name)))
        except ProcessLookupError:
            continue
        if not set(mask)<=cpus:
            raise RuntimeError(f'thread escaped placement {task}')
        masks[task.name] = mask
    policy_log = output('numactl','--show')
    if plan['policy'].startswith('--membind='):
        bound = next(line.split()[1:] for line in policy_log.splitlines() if line.startswith('membind:'))
        if 'policy: bind' not in policy_log or set(map(int,bound))!=set(plan['nodes']):
            raise RuntimeError(f'memory binding mismatch {policy_log}')
    return dict(**plan,main=actual,threads=p,worker_masks=workers,task_masks=masks,
                numactl_show=policy_log,
                numa_maps=Path('/proc/self/numa_maps').read_text().splitlines()[:3])
