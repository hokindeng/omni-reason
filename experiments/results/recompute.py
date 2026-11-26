"""Offline aggregation of frozen judgments and scalar measurements (stdlib only)."""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import fmean
import argparse
import csv
import hashlib
import json
import math


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, context):
    require(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10),
            f'{context}: {actual} != {expected}')


def unique(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        require(key not in result, f'duplicate identity {key}')
        result[key] = row
    return result


def recompute(root):
    root = Path(root).resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    required = {'data/' + name for name in [
        'raw-judgments.csv', 'main-per-task.json', 'expected-main-summary.json',
        'training-cohorts.json', 'training-samples.csv', 'expected-training-per-task.csv',
        'data-scale-samples.csv', 'validation-per-draw.csv', 'expected-validation-summary.json',
        'target-metrics-per-sample.csv', 'expected-target-metrics-macro.csv',
        'target-metric-protocol.json', 'external-official-aggregates.json',
        'closed-mini-judgments.csv', 'closed-mini-source-bindings.json',
        'training-psnr-per-sample.csv', 'expected-training-psnr.csv',
        'external-per-video.json', 'vbench-summary-constants.json',
        *['supplementary/' + n for n in ['task-splits.json', 'mini-per-sample.json',
          'additional-per-task.json', 'data-scale-results.json', 'adapter-sensitivity.json', 'README.md']]]}
    require(set(manifest['files']) == required, 'manifest must bind every required input')
    for rel, meta in manifest['files'].items():
        path = (root / rel).resolve()
        require(path.is_relative_to(root), 'manifest path escapes package')
        raw = path.read_bytes()
        require(len(raw) == meta['bytes'] and hashlib.sha256(raw).hexdigest() == meta['sha256'],
                f'file integrity mismatch: {rel}')
    data = root / 'data'

    def js(rel):
        return json.loads((data / rel).read_text())

    def csvrows(rel):
        with (data / rel).open(newline='') as handle:
            return list(csv.DictReader(handle))

    tasks = js('supplementary/task-splits.json')['rows']
    unique(tasks, ['task_key'])
    require(len(tasks) == 340, 'task count')
    main = {r['task_key'] for r in tasks if r['set'] == 'Main'}
    transfer = {r['task_key'] for r in tasks if r['set'] == 'Additional'}
    require(len(main) == len(transfer) == 170 and not main & transfer, 'split identity')
    families = {r['task_key']: r['family'] for r in tasks}
    raw = csvrows('raw-judgments.csv')
    raw_index = unique(raw, ['run', 'task_key', 'sample_id'])
    raw_groups = defaultdict(list)
    for r in raw:
        require(r['outcome'] in {'Pass', 'Fail', 'insufficient_evidence', 'execution_failure'}, 'unknown outcome')
        raw_groups[r['run']].append(r)

    def counters(rows):
        out = defaultdict(Counter)
        for r in rows:
            out[r['task_key']][r['outcome']] += 1
        return out

    def aggregate(counts, keys):
        c = sum((counts[k] for k in keys), Counter())
        return {'tasks': len(keys), 'task_pass': sum(counts[k]['Pass'] >= 3 for k in keys),
                'outcomes': dict(sorted(c.items())),
                'explicit_sample_pass_pct': 100 * c['Pass'] / (c['Pass'] + c['Fail']) if c['Pass'] + c['Fail'] else None}

    full = js('main-per-task.json')
    expected = js('expected-main-summary.json')
    full_results, full_counts = {}, {}
    for m in full['models']:
        mid = m['id']
        rid = {'ours': 'training/main/a-original-010000', 'ltx-native-v2v-base': 'data-scale/main/0'}.get(mid, 'main/' + mid)
        c = counters(raw_groups[rid])
        require(set(c) == main, f'Main task set {mid}')
        for task, old in full['results'][mid].items():
            require(c[task]['Pass'] == old['pass_count'] and c[task]['Fail'] == old['fail_count'], f'Main counts {mid}/{task}')
            require(c[task]['insufficient_evidence'] == old['insufficient'], f'Main insufficient {mid}/{task}')
        report = aggregate(c, main)
        require(report['task_pass'] == expected['full'][mid]['overall']['pass'], f'Main total {mid}')
        report['families'] = {}
        for family in sorted(set(families[k] for k in main)):
            fr = aggregate(c, {k for k in main if families[k] == family})
            e = expected['full'][mid]['families'][family]
            require((fr['tasks'], fr['task_pass']) == (e['n'], e['pass']), f'family {mid}/{family}')
            report['families'][family] = fr
        full_counts[mid], full_results[mid] = c, report
    require(len(full_results) == 9 and full_results['ours']['task_pass'] == 101, 'full coverage')

    mini = js('supplementary/mini-per-sample.json')
    mini_rows = unique(mini['rows'], ['task_key', 'sample_id'])
    mini_keys = {r['task_key'] for r in mini['rows']}
    require(len(mini_rows) == 141 and mini_keys <= main, 'Mini membership')
    require(all(r['sample_id'] == '000001' for r in mini['rows']), 'Mini sample selection')
    mini_results = {}
    for m in mini['models']:
        mid = m['id']
        verdicts = [r['verdicts'][mid] for r in mini['rows']]
        require(set(verdicts) <= {'Pass', 'Fail'}, 'Mini verdict')
        count = verdicts.count('Pass')
        mini_results[mid] = {'tasks': 141, 'sample_pass': count}
        require(count == expected['mini'][mid]['overall']['pass'], f'Mini total {mid}')
        mini_results[mid]['families'] = {}
        for family in sorted(set(families[k] for k in mini_keys)):
            rows = [r for r in mini['rows'] if families[r['task_key']] == family]
            passed = sum(r['verdicts'][mid] == 'Pass' for r in rows)
            e = expected['mini'][mid]['families'][family]
            require((len(rows), passed) == (e['n'], e['pass']), f'Mini family {mid}/{family}')
            mini_results[mid]['families'][family] = {'tasks': len(rows), 'sample_pass': passed}
        if mid in full_counts:
            rid = {'ours': 'training/main/a-original-010000', 'ltx-native-v2v-base': 'data-scale/main/0'}.get(mid, 'main/' + mid)
            for r in mini['rows']:
                require(raw_index[(rid, r['task_key'], r['sample_id'])]['outcome'] == r['verdicts'][mid], f'Mini reused judgment {mid}/{r["task_key"]}')
    require(len(mini_results) == 13 and mini_results['ours']['sample_pass'] == 84, 'Mini coverage')
    closed = csvrows('closed-mini-judgments.csv')
    unique(closed, ['model', 'task_key', 'sample_id'])
    require(len(closed) == 647, 'closed Mini raw coverage')
    bindings = unique(js('closed-mini-source-bindings.json'), ['model', 'batch', 'task_key', 'sample_id'])
    selected_closed = []
    for r in closed:
        binding = bindings[(r['model'], r['batch'], r['task_key'], r['sample_id'])]
        require(binding['output']['sha256'] == r['output_sha256'], 'closed Mini output binding')
        inp = next(a for a in binding['bench_assets'] if a['role'] == 'input')
        require(inp['sha256'] == r['input_sha256'], 'closed Mini input binding')
        if r['task_key'] in mini_keys:
            require(r['outcome'] == mini_rows[(r['task_key'], r['sample_id'])]['verdicts'][r['model']], 'closed raw Mini verdict differs')
            selected_closed.append(r)
    require(len(selected_closed) == 564, 'closed Mini common141 coverage')
    require(Counter(r['batch'] for r in selected_closed) == {'old100': 324, 'added70': 240}, 'closed Mini batch split')

    additional = js('supplementary/additional-per-task.json')['rows']
    require({r['task_key'] for r in additional} == transfer, 'Transfer task set')
    transfer_results = {}
    for mid, rid in [('ours', 'training/additional/a-original-010000'), ('base', 'data-scale/additional/0')]:
        c = counters(raw_groups[rid])
        for r in additional:
            task, old = r['task_key'], r[mid]
            require(c[task]['Pass'] == old['pass_count'] and c[task]['Fail'] == old['fail_count'], f'Transfer {mid}/{task}')
            require(c[task]['insufficient_evidence'] == old['insufficient'], f'Transfer insufficient {mid}/{task}')
        report = aggregate(c, transfer)
        report.update(actual_source_samples=849, generated=827, unsupported=22)
        require(sum(report['outcomes'].values()) == 827, 'Transfer generated count')
        transfer_results[mid] = report
    require([transfer_results[m]['task_pass'] for m in ['ours', 'base']] == [16, 2], 'Transfer score')

    # CSV -> raw judgment identity must match exactly; non-video slots are explicit.
    def check_samples(filename, expected_count):
        rows = csvrows(filename)
        index = unique(rows, ['run', 'task_key', 'sample_id'])
        require(len(index) == expected_count, f'coverage {filename}')
        for key, r in index.items():
            if r['outcome'] in {'unsupported', 'source_missing'}:
                require(key not in raw_index, f'non-video slot has a judgment {key}')
            else:
                require(key in raw_index and raw_index[key]['outcome'] == r['outcome'], f'raw judgment differs {key}')
                require(len(r['output_sha256']) == 64, f'output identity absent {key}')
        return rows

    training = check_samples('training-samples.csv', 24374)
    groups = defaultdict(list)
    for r in training:
        groups[(r['split'], r['point'])].append(r)
    require(len(groups) == 29, 'training run count')
    cohort = js('training-cohorts.json')
    require(Counter(cohort.values()) == {'original100': 100, 'added70': 70}, 'cohorts')
    training_expected = csvrows('expected-training-per-task.csv')
    for r in training_expected:
        split = {'seen': 'main', 'unseen': 'additional'}[r['split']]
        c = counters(groups[(split, r['point_dir'])])[r['task_id']]
        for outcome in ['Pass', 'Fail', 'insufficient_evidence']:
            require(c[outcome] == int(r[outcome]), f'training {split}/{r["point_dir"]}/{r["task_id"]}/{outcome}')
    progress = []
    for point in sorted({point for split, point in groups if split == 'main'}):
        c = counters(groups[('main', point)])
        result = {'point': point, 'main': aggregate(c, main),
                  'original100': aggregate(c, {k for k, v in cohort.items() if v == 'original100'})['task_pass'],
                  'added70': aggregate(c, {k for k, v in cohort.items() if v == 'added70'})['task_pass'],
                  'transfer': aggregate(counters(groups[('additional', point)]), transfer) if ('additional', point) in groups else None,
                  'on_final_ancestry': point not in {'k170-064000', 'k170-096000', 'k170-128000'}}
        progress.append(result)

    psnr_rows = csvrows('training-psnr-per-sample.csv')
    unique(psnr_rows, ['split', 'checkpoint', 'task_key', 'sample_id'])
    require(len(psnr_rows) == 24374, 'training PSNR coverage')
    sample_map = unique(training, ['run', 'task_key', 'sample_id'])
    psnr_groups = defaultdict(lambda: defaultdict(list))
    for r in psnr_rows:
        split = {'seen': 'main', 'unseen': 'additional'}[r['split']]
        key = (f'training/{split}/{r["checkpoint"]}', r['task_key'], r['sample_id'])
        require(sample_map[key]['output_sha256'] == r['prediction_sha256'], 'training PSNR output hash differs')
        require(sample_map[key]['source_sample_id'] == r['source_sample_id'], 'training PSNR source differs')
        mse = float(r['sse_rgb_uint8']) / int(r['scored_rgb_values']) / (255 ** 2)
        close(mse, float(r['mse']), 'PSNR scalar MSE')
        close(-10 * math.log10(mse), float(r['psnr_db']), 'PSNR scalar dB')
        psnr_groups[(r['split'], r['checkpoint'])][r['task_key']].append(float(r['psnr_db']))
    psnr_results = []
    for e in csvrows('expected-training-psnr.csv'):
        tasks_at_point = psnr_groups[(e['split'], e['checkpoint'])]
        require(len(tasks_at_point) == int(e['tasks']), 'PSNR task coverage')
        require(sum(map(len, tasks_at_point.values())) == int(e['samples']), 'PSNR sample coverage')
        value = fmean(fmean(values) for values in tasks_at_point.values())
        close(value, float(e['task_macro_psnr_db']), 'training PSNR macro')
        psnr_results.append({'split': e['split'], 'checkpoint': e['checkpoint'], 'tasks': len(tasks_at_point), 'task_macro_psnr_db': value})

    scale = check_samples('data-scale-samples.csv', 8500)
    scale_source = js('supplementary/data-scale-results.json')
    scales = []
    sg = defaultdict(list)
    for r in scale:
        sg[(int(r['point']), r['split'])].append(r)
    for e in scale_source['points']:
        n, split = e['training_records'], e['split']
        rr = sg[(n, split)]
        c = counters(rr)
        keys = main if split == 'main' else transfer
        require(set(c) == keys and len(rr) == 850, 'scale slot coverage')
        report = aggregate(c, keys)
        require(report['task_pass'] == e['task_pass'], f'scale score {n}/{split}')
        for t in scale_source['task_records']:
            if t['training_records'] == n and t['split'] == ('Main' if split == 'main' else 'Transfer'):
                for public, outcome in [('pass', 'Pass'), ('fail', 'Fail'), ('insufficient_evidence', 'insufficient_evidence'), ('unsupported', 'unsupported')]:
                    require(t[public] == c[t['task_key']][outcome], f'scale task {n}/{split}/{t["task_key"]}')
        if split == 'main':
            report['mini_pass'] = sum(r['outcome'] == 'Pass' for r in rr if r['sample_id'] == '000001' and r['task_key'] in mini_keys)
            require(report['mini_pass'] == e['mini_pass'], 'scale Mini')
        else:
            require(report['outcomes'].get('unsupported') == 22 and report['outcomes'].get('source_missing') == 1, 'Transfer nominal vs actual slots')
        scales.append({'training_records': n, 'split': split, 'updates': e['updates'], **report})

    diag = js('supplementary/adapter-sensitivity.json')
    flag_keys = {(r['task_key'], r['sample_id']) for r in diag['flags']}
    require(len(diag['flags']) == 128 and len(flag_keys) == 120, 'diagnostic flags')
    full_keep = main - {task for task, sample in flag_keys}
    mini_keep = mini_keys - {task for task, sample in flag_keys if sample == '000001'}
    require((len(full_keep), len(mini_keep)) == (142, 123), 'diagnostic independent masks')
    for r in diag['roster']:
        require(r['retained_full142'] == (r['task_key'] in full_keep), 'Full diagnostic roster')
        require(r['retained_mini123'] == (r['task_key'] in mini_keep), 'Mini diagnostic roster')
    diagnostics = []
    for e in diag['scores']:
        mid = e['model']
        fp = aggregate(full_counts[mid], full_keep)['task_pass'] if mid in full_counts else None
        mp = sum(r['verdicts'][mid] == 'Pass' for r in mini['rows'] if r['task_key'] in mini_keep)
        require((fp, mp) == (e['full_pass'], e['mini_pass']), f'diagnostic score {mid}')
        diagnostics.append({'model': mid, 'full_pass': fp, 'full_n': 142 if fp is not None else None, 'mini_pass': mp, 'mini_n': 123})

    loss_rows = csvrows('validation-per-draw.csv')
    unique(loss_rows, ['point', 'split', 'task_key', 'draw'])
    require(len(loss_rows) == 13440, 'loss row count')
    losses, paired_pins = defaultdict(list), {}
    for r in loss_rows:
        losses[(r['split'], r['point'], r['task_key'])].append(float(r['loss']))
        key = (r['split'], r['task_key'], r['draw'])
        pin = tuple(r[k] for k in ['protocol_sha256', 'x0_sha256', 'target_latent_sha256', 'noise_sha256', 'noisy_sha256', 'velocity_target_sha256', 'sigma', 'sigma_seed', 'noise_seed'])
        require(key not in paired_pins or paired_pins[key] == pin, f'loss paired draw mismatch {key}')
        paired_pins[key] = pin
        expected_weight = next(e['checkpoint_sha256'] for e in scale_source['points'] if str(e['training_records']) == r['point'])
        require(r['checkpoint_sha256'] == expected_weight, 'loss checkpoint mismatch')
    loss_by_split = defaultdict(list)
    for (split, point, task), values in losses.items():
        require(len(values) == 8, 'loss draws per task')
        loss_by_split[(split, point)].append(fmean(values))
    loss_summary = js('expected-validation-summary.json')
    loss_results = []
    for (split, point), values in sorted(loss_by_split.items()):
        close(fmean(values), loss_summary['splits'][split]['points'][point]['loss'], f'loss {split}/{point}')
        require(len(values) == (170 if split == 'main' else 166), 'loss task count')
        loss_results.append({'split': split, 'point': point, 'tasks': len(values), 'loss': fmean(values)})

    metrics = ['psnr', 'mse_x1000', 'ssim', 'ms_ssim', 'lpips', 'clip']
    metric_rows = csvrows('target-metrics-per-sample.csv')
    unique(metric_rows, ['model', 'task_key', 'sample_id'])
    require(len(metric_rows) == 6800, 'target metric coverage')
    metric_results = []
    for e in csvrows('expected-target-metrics-macro.csv'):
        selected = [r for r in metric_rows if r['model'] == e['model'] and (e['subset'] == 'all' or r['task_key'].startswith(e['subset'] + ':'))]
        out = {'model': e['model'], 'subset': e['subset']}
        for metric in metrics:
            by_task = defaultdict(list)
            for r in selected:
                if r[metric] and math.isfinite(float(r[metric])):
                    by_task[r['task_key']].append(float(r[metric]))
            count = sum(map(len, by_task.values()))
            require((len(by_task), count) == (int(e[metric + '_tasks']), int(e[metric + '_samples'])), f'{metric} coverage')
            value = fmean(fmean(v) for v in by_task.values())
            close(value, float(e[metric]), f'{e["model"]}/{e["subset"]}/{metric}')
            out[metric] = {'value': value, 'tasks': len(by_task), 'samples': count}
        metric_results.append(out)

    external = js('external-official-aggregates.json')
    external_results = {}
    for bench in ['v2vbench', 'vace', 'vbench']:
        for metric in external[bench]['metrics']:
            close(metric['a10k'] - metric['base'], metric['a10k_minus_base'], bench + '/' + metric['metric'])
        external_results[bench] = {'status': 'retained_official_aggregate_not_recomputed_from_videos', 'metrics': external[bench]['metrics']}
    external_results['vbench']['official_aggregates'] = external['vbench']['official_aggregates']

    external_values, external_task_values, external_universes = {}, {}, {}
    external_rows = js('external-per-video.json')
    require(len(external_rows) == 64, 'external metric/model coverage')

    def reduce_metric(metric, rr):
        if metric == 'subject_consistency':
            weights = [r['actual_loaded_frames'] - 1 for r in rr]
            numerator, denominator = sum(r['video_results'] * w for r, w in zip(rr, weights)), sum(weights)
        elif metric == 'background_consistency':
            numerator, denominator = sum(r['video_sim'] for r in rr), sum(r['cnt_per_video'] for r in rr)
        elif metric in {'object_class', 'multiple_objects', 'scene'}:
            numerator, denominator = sum(r['success_frame_count'] for r in rr), sum(r['frame_count'] for r in rr)
        elif metric == 'spatial_relationship':
            values = [v for r in rr for v in r['frame_results']]
            numerator, denominator = sum(values), len(values)
        elif metric == 'imaging_quality':
            numerator, denominator = sum(r['video_results'] for r in rr) / 100, len(rr)
        elif metric == 'human_action':
            numerator, denominator = sum(r['cor_num_per_video'] for r in rr), len(rr)
        else:
            require(metric in {'aesthetic_quality', 'appearance_style', 'color', 'dynamic_degree', 'motion_smoothness', 'overall_consistency', 'temporal_flickering', 'temporal_style'}, 'unknown external reducer')
            numerator, denominator = sum(r['video_results'] for r in rr), len(rr)
        require(denominator > 0, 'external denominator')
        return numerator / denominator, numerator, denominator

    for record in external_rows:
        model, bench, metric, rr = record['model'], record['benchmark'], record['metric'], record['rows']
        unique(rr, ['case_id'])
        den = record['denominators']
        if bench == 'v2vbench':
            require(len(rr) == den['scored'] == den['expected'] == 150, 'V2V coverage')
            value = fmean(r['value'] for r in rr)
            all_ids = [r['case_id'] for r in rr]
        else:
            excluded, static = record['official_exclusions'], record['static_exclusions']
            all_ids = [r['case_id'] for r in rr + excluded + static]
            require(len(all_ids) == len(set(all_ids)) == den['expected_candidates'], 'external duplicate/missing/exclusion coverage')
            require(len(rr) == den['scored'] and len(excluded) == den['officially_excluded'] and len(static) == den['static_excluded'], 'external exclusion denominator')
            value, numerator, denominator = reduce_metric(metric, rr)
            expected_reduce = record['official_reduction']
            close(numerator, expected_reduce['numerator'], 'external numerator')
            require(denominator == expected_reduce['denominator'], 'external reduction denominator')
            if bench == 'vace' and record['task_reductions']:
                grouped = defaultdict(list)
                for r in rr: grouped[r['task']].append(r)
                values = {task: reduce_metric(metric, part)[0] for task, part in grouped.items()}
                require(set(values) == set(record['task_reductions']), 'VACE task group coverage')
                for task, task_value in values.items():
                    close(task_value, record['task_reductions'][task]['value'], 'VACE task reduction')
                external_task_values[f'{model}/{metric}'] = values
        close(value, record['expected_value'], f'external {bench}/{model}/{metric}')
        published = next(r[model] for r in external[bench]['metrics'] if r['metric'] == metric)
        close(value, published, 'external paper value')
        external_values[f'{model}/{bench}/{metric}'] = value
        external_universes[(model, bench, metric)] = set(all_ids)
    for model, bench, metric in external_universes:
        require(external_universes[('base', bench, metric)] == external_universes[('a10k', bench, metric)], 'external paired candidate set differs')
    constants = js('vbench-summary-constants.json')
    official_aggregates = {}
    for model in ['base', 'a10k']:
        normalized = {}
        for key in constants['TASK_INFO']:
            bounds = constants['NORMALIZE_DIC'][key]
            raw_value = external_values[f'{model}/vbench/{key.replace(" ", "_")}']
            normalized[key] = (raw_value - bounds['Min']) / (bounds['Max'] - bounds['Min']) * constants['DIM_WEIGHT'][key]
        scores = {name: sum(normalized[k] for k in constants[field]) / sum(constants['DIM_WEIGHT'][k] for k in constants[field])
                  for name, field in [('quality', 'QUALITY_LIST'), ('semantic', 'SEMANTIC_LIST')]}
        scores['total'] = (scores['quality'] * constants['QUALITY_WEIGHT'] + scores['semantic'] * constants['SEMANTIC_WEIGHT']) / (constants['QUALITY_WEIGHT'] + constants['SEMANTIC_WEIGHT'])
        for key, value in scores.items(): close(value, external['vbench']['official_aggregates'][key][model], 'VBench official aggregate')
        official_aggregates[model] = scores
    for value in external_results.values():
        value['status'] = 'recomputed_from_retained_per_video_measurements_not_pixel_rescored'

    return {'status': 'PASS_OFFLINE_NUMERIC_AGGREGATION', 'input_files_verified': len(manifest['files']),
            'raw_judgments': len(raw), 'full': full_results, 'mini': mini_results, 'transfer': transfer_results,
            'training_progress': progress, 'training_runs': len(groups), 'data_scale': scales,
            'adapter_diagnostics': diagnostics, 'validation_loss': loss_results, 'validation_observations': len(loss_rows),
            'closed_mini_raw_judgments': len(closed), 'closed_mini_common_judgments': len(selected_closed),
            'training_psnr': psnr_results, 'training_psnr_rows': len(psnr_rows),
            'external_recomputed_metric_model_pairs': len(external_values), 'external_scored_rows': sum(len(r['rows']) for r in external_rows),
            'vace_task_reductions': external_task_values, 'vbench_official_recomputed': official_aggregates,
            'target_consistency': metric_results, 'external': external_results,
            'limits': ['Aggregation only; no inference/Judge/metric rerun', 'Source CIs retained, not bootstrap-recomputed',
                       'This command verifies numerical inputs, not media access or pixel-level scoring',
                       'Provider-transmitted bytes not proven by recorded source mappings']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    bound = json.loads((args.data_root / 'manifest.json').read_text())['files']
    missing = [rel for rel in bound if not (args.data_root / rel).is_file()]
    if missing:
        parser.exit(1, f'{len(missing)} numerical inputs are not in {args.data_root}, e.g. {missing[0]}.\n'
                    'Run python3 experiments/results/reproduce.py first, then pass\n'
                    '--data-root work/paper-results/inputs/experiments/results.\n')
    result = recompute(args.data_root)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ['status', 'input_files_verified', 'raw_judgments', 'training_runs', 'validation_observations']}))
    for name, field in [('full', 'task_pass'), ('transfer', 'task_pass'), ('mini', 'sample_pass')]:
        row = result[name]['ours']
        print(f"Omni-Reason-1 {name}: {row[field]}/{row['tasks']}")
