"""Offline Task 14 NSYS analysis; Python standard library only."""
import argparse
import bisect
import csv
import re
import sqlite3
from collections import defaultdict, Counter
from pathlib import Path


def union_ns(intervals):
    total = 0
    end = None
    for a, b in sorted(intervals):
        if end is None or a >= end:
            total += b-a
            end = b
        elif b > end:
            total += b-end
            end = b
    return total


def classify(name, labels, kind):
    n = name.lower()
    if kind != 'kernel':
        return 'Memory operations'
    if any(x in n for x in ('flashattention_v32', 'decode_group_v11', 'decode_combine', 'pytorch_flash::', 'efficient_attention', 'fmha')):
        return 'Attention core'
    leaves = {x.rsplit('.', 1)[-1] for x in labels}
    if leaves & {'q_proj', 'k_proj', 'v_proj'}:
        return 'QKV projection'
    if 'o_proj' in leaves:
        return 'O projection'
    if leaves & {'mlp', 'gate_proj', 'up_proj', 'down_proj'}:
        return 'MLP'
    if leaves & {'input_layernorm', 'post_attention_layernorm', 'norm'}:
        return 'RMSNorm'
    if 'lm_head' in leaves:
        return 'LM head'
    if 'embed_tokens' in leaves:
        return 'Embedding'
    if 'rotary_emb' in leaves:
        return 'Rotary embedding preparation'
    if 'self_attn' in leaves:
        if 'catarraybatchedcopy' in n:
            return 'KV cache concat (inferred)'
        return 'Other self-attention'
    return 'Other kernels'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', default='results/task14_model.sqlite')
    p.add_argument('--out', default='nsys_breakdown')
    a = p.parse_args()
    db = Path(a.db).resolve()
    if not db.is_file():
        p.error(f'File not found: {db}')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(db.as_uri()+'?mode=ro', uri=True)
    tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    strings = dict(c.execute('SELECT id,value FROM StringIds'))
    ranges = defaultdict(list)
    for s,e,t,txt,tid in c.execute('SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS WHERE end > start AND globalTid IS NOT NULL'):
        label = txt or strings.get(tid) or ''
        ranges[t].append((s,e,label.lstrip(':')))
    scenario_re = re.compile(r'N(\d+)_(baseline|prefill_only|decode_only|full_custom)$')
    scenarios = []
    phase_ranges = {}
    for t, rs in ranges.items():
        for s,e,label in rs:
            m = scenario_re.fullmatch(label)
            if not m:
                continue
            key = (int(m[1]),m[2])
            if key in phase_ranges:
                raise RuntimeError(f'Duplicate scenario {key}')
            phases = {}
            for ps,pe,pl in rs:
                if s <= ps and pe <= e and pl in ('Prefill','Decode'):
                    if pl.lower() in phases:
                        raise RuntimeError(f'Duplicate phase {key} {pl}')
                    phases[pl.lower()] = (ps,pe,t)
            if set(phases) != {'prefill','decode'}:
                raise RuntimeError(f'Missing phase ranges: {key} {phases}')
            steps = sum(s <= x and y <= e and bool(re.fullmatch(r'Decode_step_\d+', l)) for x,y,l in rs)
            phase_ranges[key] = phases
            scenarios.append((t,s,e,key,steps))
    if not scenarios:
        raise RuntimeError('No expected N*_mode NVTX scenarios found')
    # Sweep NVTX starts separately on each host thread; API start determines scope.
    apis = defaultdict(list)
    for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
        if table not in tables:
            continue
        for s,e,t,cid,nid in c.execute(f'SELECT start,end,globalTid,correlationId,nameId FROM {table}'):
            if t is not None:
                apis[t].append((s,e,cid,strings.get(nid,'?')))
    by_corr = defaultdict(list)
    api_stats = defaultdict(list)
    for t, rows in apis.items():
        rs = sorted(ranges[t]); j = 0; active = []
        thread_cases = [(s,e,k) for tid,s,e,k,_ in scenarios if tid == t]
        for s,e,cid,name in sorted(rows, key=lambda r:r[0]):
            while j < len(rs) and rs[j][0] <= s:
                active.append(rs[j]); j += 1
            active = [r for r in active if r[1] > s]
            labels = tuple(r[2] for r in active)
            key = next((k for x,y,k in thread_cases if x <= s < y),None)
            phase = None
            if key:
                phase = next((ph for ph,(x,y,_) in phase_ranges[key].items() if x <= s < y),None)
                if phase:
                    api_stats[key,phase].append((s,e,name))
            if cid is not None:
                by_corr[cid].append((s,e,t,name,key,phase,labels))
    activities = defaultdict(list)
    quality = Counter()
    unmatched = Counter()
    for kind,table in [('kernel','CUPTI_ACTIVITY_KIND_KERNEL'),('memcpy','CUPTI_ACTIVITY_KIND_MEMCPY'),('memset','CUPTI_ACTIVITY_KIND_MEMSET')]:
        if table not in tables:
            continue
        col = 'demangledName' if kind == 'kernel' else 'NULL'
        for s,e,cid,pid,dev,nid in c.execute(f'SELECT start,end,correlationId,globalPid,deviceId,{col} FROM {table}'):
            if e is None or s is None or e < s:
                quality[kind+'_invalid'] += 1; continue
            quality[kind+'_total'] += 1
            quality[kind+'_total_ns'] += e-s
            name = strings.get(nid,'?') if kind == 'kernel' else kind
            candidates = [r for r in by_corr.get(cid,[]) if r[0] <= s and pid is not None and r[2] >> 24 == pid >> 24]
            # Never guess when process or correlation cannot be established.
            scopes = {(r[4],r[5],r[6]) for r in candidates}
            if len(scopes) != 1:
                reason = 'no_match' if not scopes else 'ambiguous'
                quality[kind+'_'+reason] += 1
                unmatched[kind,reason,name] += 1
                continue
            key,phase,labels = next(iter(scopes))
            if not key or not phase:
                quality[kind+'_outside_phase'] += 1
                unmatched[kind,'outside_phase',name] += 1
                continue
            quality[kind+'_assigned'] += 1
            quality[kind+'_assigned_ns'] += e-s
            activities[key,phase].append((s,e,kind,classify(name,labels,kind),name,dev))
    c.close()
    def write(name, rows):
        if not rows:
            return
        with (out/name).open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    phase_rows=[]; modules=[]; attention=[]
    for tid,cs,ce,key,steps in sorted(scenarios,key=lambda r:r[3]):
        for ph,(ps,pe,_) in phase_ranges[key].items():
            ev = activities[key,ph]
            ks = [r for r in ev if r[2]=='kernel']
            denom = sum(e-s for s,e,*_ in ks)
            count = 1 if ph=='prefill' else steps
            if count <= 0:
                raise RuntimeError(f'No Decode_step markers for {key}')
            base = dict(N=key[0],mode=key[1],phase=ph,forward_count=count)
            iv = [(s,e) for s,e,*_ in ev]
            start = min([ps]+[s for s,e in iv]); end=max([pe]+[e for s,e in iv])
            busy = union_ns(iv); span=end-start
            gpu_span = max((e for s,e in iv),default=ps)-min((s for s,e in iv),default=ps)
            api = api_stats[key,ph]
            launches=[(s,e) for s,e,n in api if 'launchkernel' in n.lower()]
            syncs=[(s,e) for s,e,n in api if 'synchronize' in n.lower()]
            other_phase = 'decode' if ph=='prefill' else 'prefill'
            other_iv=[(s,e) for s,e,*_ in activities[key,other_phase]]
            overlap=busy+union_ns(other_iv)-union_ns(iv+other_iv)
            # Time with no assigned GPU activity inside phase envelope; not a CPU attribution.
            phase_rows.append(dict(base,cpu_nvtx_ms=(pe-ps)/1e6,phase_envelope_ms=span/1e6,phase_envelope_ms_per_forward=span/1e6/count,kernel_sum_ms=denom/1e6,kernel_sum_ms_per_forward=denom/1e6/count,gpu_activity_union_ms=busy/1e6,gpu_activity_span_ms=gpu_span/1e6,gpu_internal_gap_ms=(gpu_span-busy)/1e6,envelope_without_assigned_activity_ms=(span-busy)/1e6,gpu_activity_pct=100*busy/span if span else 0,phase_gpu_overlap_ms=overlap/1e6,activity_after_cpu_range_ms=max(0,end-pe)/1e6,kernel_count=len(ks),memcpy_count=sum(r[2]=='memcpy' for r in ev),memset_count=sum(r[2]=='memset' for r in ev),launch_api_count=len(launches),launch_api_sum_ms=sum(e-s for s,e in launches)/1e6,sync_api_sum_ms=sum(e-s for s,e in syncs)/1e6,device_count=len({r[-1] for r in ev})))
            by_module=defaultdict(list); by_name=defaultdict(list)
            for s,e,kind,cat,name,dev in ev:
                by_module[cat].append((s,e))
                if cat=='Attention core': by_name[name].append((s,e))
            for cat, intervals in sorted(by_module.items()):
                ns=sum(e-s for s,e in intervals)
                modules.append(dict(base,module=cat,activity_count=len(intervals),sum_ms=ns/1e6,ms_per_forward=ns/1e6/count,kernel_pct=100*ns/denom if denom and cat!='Memory operations' else ''))
            for name, intervals in sorted(by_name.items()):
                ns=sum(e-s for s,e in intervals)
                attention.append(dict(base,kernel=name,calls=len(intervals),sum_ms=ns/1e6,mean_us=ns/len(intervals)/1e3,ms_per_forward=ns/1e6/count))
    write('phase_summary.csv',phase_rows)
    write('module_breakdown.csv',modules)
    write('attention_kernels.csv',attention)
    write('unmatched_summary.csv',[dict(kind=k,reason=r,name=n,count=v) for (k,r,n),v in unmatched.most_common()])
    expected={(n,m) for n in (150,1024,4096) for m in ('baseline','prefill_only','decode_only','full_custom')}
    found=set(phase_ranges)
    with (out/'quality.txt').open('w') as f:
        def log(x): print(x); print(x,file=f)
        log(f'Scenarios: {len(found)}; missing={sorted(expected-found)}; extra={sorted(found-expected)}')
        for k,v in sorted(quality.items()): log(f'{k}: {v}')
        for kind in ('kernel','memcpy','memset'):
            total=quality[kind+'_total']; assigned=quality[kind+'_assigned']
            if total: log(f'{kind} assigned coverage: {assigned}/{total} ({100*assigned/total:.3f}%)')
        for row in phase_rows:
            log(f"N={row['N']} {row['mode']} {row['phase']}: forwards={row['forward_count']} kernels={row['kernel_count']}")
        log('Module attribution uses host launch correlation + NVTX; KV concat inferred by name. Rotary application may be in Other self-attention.')
        log('Phase envelope is CPU NVTX range extended to assigned GPU activity; gaps are not proof of CPU bottleneck. Adjacent phases may overlap; do not sum envelopes as E2E.')
        log('Profiler instrumentation affects times. Memory operations excluded from kernel_pct. Inspect coverage before interpretation.')
    if found != expected or any(not r['kernel_count'] for r in phase_rows) or quality['kernel_assigned'] != quality['kernel_total']:
        print('WARNING: incomplete kernel coverage or unexpected scenarios; inspect quality.txt before interpreting.')
    print('Saved:',out)

if __name__ == '__main__': main()
