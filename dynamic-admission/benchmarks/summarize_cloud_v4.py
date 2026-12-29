"""Verify complete, paired runs and reduce one paired block at a time."""
from collections import defaultdict
import csv
import argparse
import numpy as np
from cloud_common import *

TABLES = ['updates_cloud','attribution_nostop_cloud','speedups_cloud','e2e_cloud',
          'scaling_cloud','latency_cloud_us','memory_cloud','fptas_baseline_cloud','wadc_ablation_cloud']


def write_csv(out,name,rows):
    assert rows
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = out/(name+'.partial')
    with tmp.open('w',newline='',encoding='utf8') as f:
        w = csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out/(name+'.csv'))


def totals(rows,event='true'):
    selected = [r for r in rows if r['event']==event]
    return dict(ms=sum(r['update_ns'] for r in selected)/1e6,
                internal_joins=sum(r['internal_joins'] for r in selected),
                early_stops=sum(r['early_stops'] for r in selected),count=len(selected))


def quant(ns):
    return dict(zip(('p50_us','p95_us','p99_us'),np.percentile(ns,[50,95,99])/1000))


def reduce_b(key,block,rows):
    for order in ('zipf','repeat','local','monotone'):
        curves,local,metrics = {},{},{}
        exact = None
        for mode,run in block.items():
            batches = [(r,r['orders'][order]) for r in run['rows']]
            opts = [z['exact'] for _,z in batches]
            if exact is None:
                exact = opts
            assert exact==opts
            chunks = []
            per = {}
            worst = 0.
            for r,z in batches:
                assert len(z['ns'])==(8 if run['job']['smoke'] else 1024)
                assert z['seed']==1001+r['epoch']
                g = max(gap(v,o) for v,o in zip(z['values'],z['exact'],strict=True))
                assert g==z['max_gap']
                worst = max(worst,g)
                cost = (r['update_ns'] if r['event']!='empty' else 0)+z['setup']
                chunks.append((cost,z['ns']))
                if r['event']=='true':
                    per[r['epoch']] = cumulative([chunks[-1]])
            curves[mode] = cumulative(chunks)
            local[mode] = per
            metrics[mode] = dict(**key,mode=mode,order=order,queries=len(curves[mode]),
                build_ms=chunks[0][0]/1e6,updates_ms=sum(c for c,_ in chunks[1:])/1e6,
                true_epochs=len(per),empty_epochs=len(batches)-1-len(per),
                hits=sum(z['hits'] for _,z in batches),service_ms=curves[mode][-1]/1e6,
                audit_ms=sum(z['audit_ns'] for _,z in batches)/1e6,max_gap_pct=worst)
        q = crossover(curves[VW],curves[DUAL])
        epochs = {i:crossover(local[VW][i],local[DUAL][i]) for i in local[VW]}
        for mode,row in metrics.items():
            row['over_vw'] = row['service_ms']/metrics[VW]['service_ms']
            if mode==VW:
                row.update(Q_star_cum=q,Q_star_epoch=json.dumps(epochs))
            rows.append(row)


def validate_e(job,rows):
    mode = job['mode']
    mem = job['suite']=='E-Mem'
    q = 8 if job['smoke'] else 64 if mem and mode==PQ else 1024
    if mem:
        names = ['zipf'] if mode==MPQ else ['row-serpentine']
    elif mode in ('FB',EX):
        offset = job['rep']%4
        names = ORDERS[offset:]+ORDERS[:offset]
        assert len({z['setup'] for z in rows})==1
    else:
        names = ['row-serpentine','random'] if mode==PQ else ['zipf','repeat']
    assert [z['order'] for z in rows]==names
    for z in rows:
        assert z['q']==q==len(z['ns'])==len(z['values'])==len(z['audit_ns_list'])
        if mode in (PQ,MPQ):
            assert len(z['solved'])==q and all(type(s) is bool for s in z['solved'])
            assert all(z['solved']) if mode==PQ else z['solved'][0]
        if mem and mode==PQ:
            assert len(z['sample_budgets'])==q and z['logical']['P']==0


def reduce_e(key,block,rows):
    data = {m:{r['order']:r for r in b['rows']} for m,b in block.items()}
    for order in ORDERS:
        solver = PQ if order in ('row-serpentine','random') else MPQ
        modes = ('FB',solver,EX)
        ref = data[EX][order]
        qs = (8,) if ref['q']==8 else (16,32,1024)
        # Charge the same full setup on each prefix. Re-evaluate the last
        # crossing within that prefix, independently of any later reversals.
        for q in qs:
            curves = {m:cumulative([(data[m][order]['setup'],data[m][order]['ns'][:q])])
                      for m in modes}
            for m in modes:
                z = data[m][order]
                worst = max(gap(v,o) for v,o in zip(z['values'][:q],ref['values'][:q],strict=True))
                assert worst<=5
                rows.append(dict(**key,order=order,q=q,mode=m,
                     solves=sum(z['solved'][:q]) if m==solver else None,
                     setup_ms=z['setup']/1e6,service_ms=curves[m][-1]/1e6,
                     audit_ms=sum(z['audit_ns_list'][:q])/1e6,max_gap_pct=worst,**quant(z['ns'][:q]),
                     over_FB=curves[m][-1]/curves['FB'][-1],
                     Q_star_FPTAS=crossover(curves['FB'],curves[m]) if m==solver else None))


def summarize(smoke=False):
    if not __debug__:
        raise RuntimeError('enable assertions')
    out = dest(smoke)
    stamp = read(out/'identity.json')
    assert stamp['bundle']==verify_bundle() and stamp['smoke']==smoke
    reduce_shards(out, stamp, smoke)


def reduce_shards(out, stamp, smoke):
    """Reduce a complete run after the caller authenticates its manifest."""
    if not __debug__:
        raise RuntimeError('enable assertions')
    tabs = {n:[] for n in TABLES}
    updates,att,speed,e2e,scale,lat,mem,baseline,wadc = tabs.values()
    plan = list(matrix(smoke))
    paired = defaultdict(list)
    for j in plan:
        paired[j['suite'],j['series'],j['rep'],j['p']].append(j)
    assert {p.stem for p in (out/'runs').glob('*.json')}=={j['key'] for j in plan}
    roots,base_time = {},{}
    all_epochs = {s:[('build' if i==0 else 'true' if f['fronts'] else 'empty')
                  for i,f in enumerate(read(DATA/(s+'.json'))['frames'])]
                  for s in {j['series'] for j in plan}}
    checks = audited = 0
    for (suite,series,rep,p),jobs in paired.items():
        block = {}
        key = dict(series=series,rep=rep,threads=p)
        expected = 2 if smoke else (12 if series in ('PAI-5min','PAI-large') else
                   60 if series=='PAI-1min' else 100 if series in PAI else 11)
        for j in jobs:
            b = read(out/'runs'/(j['key']+'.json'))
            assert b['tag']==stamp['tag'] and b['job']==j and b['affinity']['threads']==p
            mode = j['mode']
            block[mode] = b
            if not suite.startswith('E'):
                assert [r['epoch'] for r in b['rows']]==list(range(expected))
                assert [r['event'] for r in b['rows']]==all_epochs[series][:expected]
            else:
                validate_e(j,b['rows'])
            for r in b['rows']:
                if 'root' in r:
                    ident = (series,r['epoch'],'spine' if mode=='FS' else 'balanced')
                    if ident in roots:
                        checks += 1
                    assert roots.setdefault(ident,r['root'])==r['root'],(ident,j)
                audited += (int('root' in r) if not suite.startswith('E') else r['q'])
                audited += sum(len(z['ns']) for z in r.get('orders',{}).values())
                audited += sum(len(z['audit']) for z in r.get('latency',{}).values())
        if suite=='A':
            for m,b in block.items():
                updates.extend(dict(**key,mode=m,**r,ms=r['update_ns']/1e6) for r in b['rows'])
            for event in ['true','empty','build']:
                t = {m:totals(b['rows'],event) for m,b in block.items()}
                if not t[VW]['count']:
                    continue
                for m,z in t.items():
                    speed.append(dict(**key,event=event,mode=m,**z,over_vw=z['ms']/t[VW]['ms']))
                if NS in t:
                    att.append(dict(**key,event=event,coupled_over_nostop=t[CO]['ms']/t[NS]['ms'],
                        nostop_over_vw=t[NS]['ms']/t[VW]['ms'],
                        **{m+'_'+k:z[k] for m,z in t.items() if m in (CO,NS,VW)
                           for k in ('internal_joins','early_stops','ms')}))
        elif suite=='B':
            reduce_b(key,block,e2e)
        elif suite=='C':
            ms = {m:totals(b['rows'])['ms'] for m,b in block.items()}
            for m,b in block.items():
                if p==1:
                    base_time[series,rep,m] = ms[m]
                t1 = None if smoke else base_time[series,rep,m]
                scale.append(dict(**key,mode=m,ms=ms[m],t1_over_tp=None if smoke else t1/ms[m],
                    efficiency=None if smoke else t1/ms[m]/p,FB_over_vw=ms['FB']/ms[VW],
                    nodes=json.dumps(b['affinity']['nodes'])))
        elif suite=='D':
            for m,b in block.items():
                if m==WB:
                    t = totals(b['rows'])
                    wadc.append(dict(**key,mode=m,**t,VW_over_WB=totals(block[VW]['rows'])['ms']/t['ms']))
                    continue
                for order in ('monotone','random','jump'):
                    for path in ('value','full','audit'):
                        ns = [dt for r in b['rows'] for dt in r['latency'][order][path]]
                        assert len(ns)==expected*(8 if smoke else 1024)
                        lat.append(dict(**key,mode=m,order=order,path=path,n=len(ns),**quant(ns)))
        elif suite=='E':
            reduce_e(key,block,baseline)
        else:
            for m,b in block.items():
                phases = b['memory']
                peak = phases['update' if suite=='A-Mem' else 'service']
                init = phases['build']
                if not smoke:
                    assert all(z['VmHWM'] and z['ru_maxrss'] for z in (init,peak))
                logical = [z['logical'] for z in b['rows']]
                assert all(z['P']==z['R']+z['I_meta_v3']+z['I_core'] for z in logical)
                mem.append(dict(**key,suite=suite,mode=m,pid=b['pid'],order=b['rows'][0].get('order'),
                    q=b['rows'][0].get('q'),
                    post_build_rss=init['rss'],build_VmHWM=init['VmHWM'],build_ru_maxrss=init['ru_maxrss'],
                    build_sampled_peak=init['sampled_peak'],build_hwm_reset=init['hwm_reset'],
                    phase='update' if suite=='A-Mem' else 'service',**peak,**logical[-1],
                    max_P=max(z['P'] for z in logical),max_T=max(z['T'] for z in logical)))
    for name,rows in tabs.items():
        write_csv(out,name,rows)
    save(out/'audit.json',dict(smoke=smoke,shards=len(plan),digest_checks=checks,
         mismatches=0,witness_checks=audited,violations=0,identity=stamp['tag']))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    summarize(ap.parse_args().smoke)
