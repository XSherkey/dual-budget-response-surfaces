"""Single entry point. Formal timing is gated on Linux, hardware and Oracle."""
import argparse
import importlib.metadata as md
import platform
import shutil
import subprocess
from cloud_common import *
import affinity

TESTS = ['tests/test_'+s+'.py' for s in ('vw_decoupled_oracle','wadc_oracle','per_query_fptas')]


def environment(smoke):
    import numba
    import numpy
    import psutil
    numba.set_num_threads(2 if smoke else 32)
    if numba.threading_layer()!='tbb':
        raise RuntimeError('TBB required')
    versions = {'python':sys.version,'executable':sys.executable,'platform':platform.platform()}
    for pkg in ('numba','numpy','llvmlite','tbb','tbb4py','psutil','highspy','pytest'):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    versions['modules'] = [m.__file__ for m in (numba,numpy,psutil)]
    versions['numactl'] = shutil.which('numactl')
    versions['libraries'] = sorted({m.path for m in psutil.Process().memory_maps()
                                     if 'tbb' in m.path.lower()})
    if not smoke and not (versions['tbb'] or versions['tbb4py']):
        raise RuntimeError('install a versioned TBB distribution')
    versions['env'] = {k:os.environ.get(k) for k in [*affinity.ENV,'NUMBA_NUM_THREADS',
                       'NUMBA_CACHE_DIR','LD_LIBRARY_PATH','PYTHONHASHSEED','PYTHONPATH']}
    versions['worker_NUMBA_NUM_THREADS'] = [2] if smoke else [1,4,16,32]
    lock = subprocess.check_output([sys.executable,'-m','pip','freeze','--all'],text=True)
    return json.dumps(versions,sort_keys=True,indent=2)+'\n'+lock


def preflight(smoke,out):
    bundle = verify_bundle()
    host = affinity.host(smoke)
    env = environment(smoke)
    ident = {k:v for k,v in host.items() if k not in ('lscpu','numa','meminfo')}
    tag = hashlib.sha256((bundle+env+json.dumps(ident,sort_keys=True)).encode()).hexdigest()
    out.mkdir(parents=True,exist_ok=True)
    stamp = out/'identity.json'
    if stamp.exists() and read(stamp)['tag']!=tag:
        raise RuntimeError('different boot, software, placement or bundle. Use a fresh extraction.')
    save(stamp,dict(tag=tag,bundle=bundle,smoke=smoke))
    save(out/'host.json',host)
    (out/'env_freeze.txt').write_text(env+'\nlaunch '+repr([sys.executable,*sys.argv])+'\n',encoding='utf8')
    shutil.copyfile(ROOT/'bundle_manifest.json',out/'bundle_manifest.json')
    log = out/('oracle_smoke.log' if smoke else 'oracle_linux.log')
    cmd = ([] if smoke else affinity.prefix(host['plans']['32'])) + [
        sys.executable,'-m','pytest','-p','no:cacheprovider','-q',*TESTS]
    with log.open('w',encoding='utf8') as f:
        rc = subprocess.call(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    last = log.read_text(encoding='utf8').strip().splitlines()[-1]
    print(last,flush=True)
    if rc or 'passed' not in last or any(x in last for x in ('failed','skipped','xfailed','error')):
        raise RuntimeError(f'Oracle gate failed. See {log}')
    return host,tag


def worker(smoke,lo,hi):
    out = dest(smoke)
    token = read(out/'identity.json')
    assert token['bundle']==verify_bundle() and token['tag']==os.environ['CLOUD_GATE']
    jobs = list(matrix(smoke))[lo:hi]
    p = jobs[0]['p']
    assert all(j['p']==p and ('Mem' not in j['suite'] or len(jobs)==1) for j in jobs)
    plan = None if smoke else read(out/'host.json')['plans'][str(p)]
    pin = affinity.verify(p,plan)
    from cloud_worker import prewarm,execute
    prewarm(p,any(j['mode']==WB for j in jobs))
    for j in jobs:
        f = out/'runs'/(j['key']+'.json')
        if f.exists():
            existing = read(f)
            assert existing['job']==j and existing['tag']==token['tag']
            continue
        print('running',j['key'],flush=True)
        payload = execute(j)
        save(f,dict(tag=token['tag'],job=j,affinity=pin,pid=os.getpid(),**payload))


def main():
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        raise RuntimeError('assertions must be enabled')
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--preflight-only',action='store_true',help='verify hardware, package and tests, then stop')
    ap.add_argument('--probe',type=int,help=argparse.SUPPRESS)
    ap.add_argument('--worker',type=int,nargs=2,help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.probe:
        plan = read(dest(False)/'host.json')['plans'][str(a.probe)]
        save(dest(False)/f'placement_{a.probe}.json',affinity.verify(a.probe,plan))
        return
    if a.worker:
        return worker(a.smoke,*a.worker)
    out = dest(a.smoke)
    os.environ.update(affinity.ENV,NUMBA_NUM_THREADS='6' if a.smoke else '32',
                      PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
    os.environ.setdefault('NUMBA_CACHE_DIR',str(out/'jit'))
    host,tag = preflight(a.smoke,out)
    if not a.smoke:
        for p in (1,4,16,32):
            cmd = affinity.prefix(host['plans'][str(p)])+[sys.executable,str(Path(__file__).resolve()),'--probe',str(p)]
            subprocess.run(cmd,cwd=ROOT,check=True,env=dict(os.environ,NUMBA_NUM_THREADS=str(p)))
    if a.preflight_only:
        print('Preflight passed. No timed jobs launched.')
        return
    plan = list(matrix(a.smoke))
    i = 0
    while i<len(plan):
        j = i+1
        p = plan[i]['p']
        if 'Mem' not in plan[i]['suite']:
            while j<len(plan) and plan[j]['p']==p and 'Mem' not in plan[j]['suite']:
                j += 1
        if not all((out/'runs'/(job['key']+'.json')).exists() for job in plan[i:j]):
            cmd = [] if a.smoke else affinity.prefix(host['plans'][str(p)])
            cmd += [sys.executable,str(Path(__file__).resolve()),'--worker',str(i),str(j)]
            if a.smoke:
                cmd.append('--smoke')
            subprocess.run(cmd,cwd=ROOT,check=True,env=dict(os.environ,NUMBA_NUM_THREADS=str(p),CLOUD_GATE=tag))
        i = j
    if verify_bundle()!=read(out/'identity.json')['bundle']:
        raise RuntimeError('bundle changed during run')
    from summarize_cloud_v4 import summarize
    from report_cloud_v4 import report
    summarize(a.smoke)
    report(a.smoke)


if __name__=='__main__':
    main()
