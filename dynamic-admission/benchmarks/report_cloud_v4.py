"""Final report and raw archive, only after successful complete reduction."""
import argparse
import csv
import tarfile
from collections import defaultdict
from statistics import median
import numpy as np
from cloud_common import *
from summarize_cloud_v4 import TABLES


def iq(vals):
    if not vals:
        return '—'
    lo,mid,hi = np.percentile(vals,[25,50,75])
    return f'{mid:.4g} [{lo:.4g}, {hi:.4g}]'


def report(smoke=False):
    out = dest(smoke)
    a = read(out/'audit.json')
    assert a['smoke']==smoke and a['identity']==read(out/'identity.json')['tag']
    host = read(out/'host.json')
    def table(name):
        with (out/(name+'.csv')).open(encoding='utf8',newline='') as f:
            return list(csv.DictReader(f))
    _,att,speed,e2e,scale,lat,mem,baseline,wadc = [table(n) for n in TABLES]
    lines = ['# '+('SMOKE ONLY · local pipeline check' if smoke else 'Phase 3 · 32 physical cores'),
        '',('Local smoke uses two unpinned threads, one repetition and eight requests. No cloud conclusions.'
            if smoke else 'Five rotated repeats after prewarming. Tables give median [Q1, Q3] of paired repeats.'),
        '',f"{a['shards']} shards. {a['digest_checks']} root comparisons, {a['mismatches']} mismatches. "
        f"{a['witness_checks']} executable witness checks, {a['violations']} failures. "
        'Balanced roots share a digest across methods. FS is checked separately.',
        '', 'All service times exclude the independent audit. Gap is the maximum percentage loss '
        'against the integer optimum, zero for zero optimum. Ratios below one favor the numerator.']
    if not smoke:
        span = host['plans']['32']['nodes']
        lines += ['',f'NUMA nodes {span}, {host["plans"]["32"]["policy"]}. '+
                  ('Cross-node traffic may affect scaling.' if len(span)>1 else 'Single-node placement.')]
    def section(title,rows,keys,metrics):
        lines.extend(['','## '+title,''])
        groups = defaultdict(list)
        for z in rows:
            groups[tuple(z[k] for k in keys)].append(z)
        lines.append('| '+' | '.join(keys+metrics)+' |')
        lines.append('|'+'---|'*(len(keys)+len(metrics)))
        for group,batch in sorted(groups.items()):
            vals = []
            for field in metrics:
                xs = [float(z[field]) for z in batch if z[field]]
                if field.startswith('Q_star'):
                    vals.append(iq(xs)+f' ({len(xs)}/{len(batch)})')
                elif field=='max_gap_pct':
                    vals.append(f'{max(xs):.5g}')
                else:
                    vals.append(iq(xs))
            lines.append('| '+' | '.join([*group,*vals])+' |')
    truth = [z for z in speed if z['event']=='true']
    ratios = defaultdict(list)
    for z in truth:
        if z['mode']!=VW:
            ratios[z['series'],z['mode']].append(float(z['over_vw']))
    negative = [f'{s} vs {m}' for (s,m),vs in ratios.items() if median(vs)<=1]
    lines += ['', '## Update regimes','',
              f'NB-VW wins {len(ratios)-len(negative)}/{len(ratios)} paired true-update comparisons. '
              'Ties or losses include '+(', '.join(negative) or 'none')+'.',
              'Empty updates and builds are separate rows in speedups_cloud.csv.']
    section('A · true updates, summed per stream',truth,['series','mode'],['ms','over_vw'])
    section('A · attribution',[z for z in att if z['event']=='true'],['series'],
            ['coupled_over_nostop','nostop_over_vw',NS+'_internal_joins',VW+'_internal_joins',VW+'_early_stops'])
    lines += ['','Q* uses the first query strictly ahead through the end. Counts show observed crossings over repeats. '
              'Missing crossings are censored. B charges build and dirty epochs only. Q_star_epoch is in e2e_cloud.csv.']
    section('B · chronological PAI',e2e,['series','order','mode'],
            ['service_ms','over_vw','Q_star_cum','max_gap_pct'])
    section('C · strong scaling',scale,['series','threads','nodes','mode'],['t1_over_tp','efficiency','FB_over_vw'])
    section('D · query paths',lat,['series','order','mode','path'],['p50_us','p95_us','p99_us'])
    section('Supplement · WADC',wadc,['series'],['ms','VW_over_WB'])
    lines += ['', 'Suite E uses a single read-only build of FB and Exact-DP per snapshot and repetition. '
              'Each order is charged the full measured setup. Stateless PQ serves row-serpentine and random. '
              'Memoized PQ starts a fresh cache for each of Zipf and repeat.',
              ('Smoke uses only eight queries per order.' if smoke else
               'The 16- and 32-query results in fptas_baseline_cloud.csv use exact prefixes of each '
               '1,024-query trace. Each prefix has its own crossover, gap, solve count and latency statistics.'),
              'Ratios below one indicate a faster batch than FB.']
    section('E · full sweeps',[z for z in baseline if z['q']==('8' if smoke else '1024')],
            ['series','order','mode'],['service_ms','over_FB','Q_star_FPTAS','max_gap_pct'])
    lines += ['','## Memory interpretation','',
        'Bytes. A fresh process is used per memory run. P is final logical storage excluding borrowed inputs. '
        'T is transient workspace. RSS includes allocator retention and JIT. Kernel high-water marks may include '
        'earlier phases if reset is unavailable. The sampled column uses 5 ms intervals. '
        'E-Mem uses a 64-query strided sample of row-serpentine for stateless PQ, including the maximum '
        'budget point of the full grid. Its peaks refer to the sample. FB and Exact-DP use all 1,024 '
        'row-serpentine queries and memoized PQ uses 1,024 Zipf queries. '
        + ('Smoke reduces all probes to eight queries and retains the maximum in the PQ sample.' if smoke else ''),
        f"Successful phase HWM resets {sum(z['hwm_reset']=='True' for z in mem)}/{len(mem)}."]
    section('Isolated memory',mem,['suite','series','mode','q'],['P','max_T','post_build_rss','VmHWM','ru_maxrss','sampled_peak'])
    tmp = out/'cloud_runs_archive.tar.gz.partial'
    with tarfile.open(tmp,'w:gz',compresslevel=3) as tf:
        for file in sorted((out/'runs').glob('*.json')):
            tf.add(file,arcname='runs/'+file.name)
    tmp.replace(out/'cloud_runs_archive.tar.gz')
    path = out/'PHASE3_CLOUD_REPORT.md'
    path.write_text('\n'.join(lines)+'\n',encoding='utf8')
    save(out/'cloud_manifest.json',dict(**a,files={p.name:sha(p) for p in sorted(out.iterdir())
        if p.is_file() and p.name!='cloud_manifest.json' and not p.name.endswith('.partial')}))
    print(path)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke',action='store_true')
    args = ap.parse_args()
    from summarize_cloud_v4 import summarize
    summarize(args.smoke)
    report(args.smoke)
