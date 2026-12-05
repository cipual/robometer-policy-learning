"""Measure expert-action accuracy of noise policies under recorded and fresh references.

Freeze selected recorded observations, sample each policy, and decode with the
serving batch-one frozen VLA. Report paired human-step errors and command changes;
these training-data probes do not estimate closed-loop task success.
Input: --config binding source windows, actor targets, models and decoder budgets.
Output: immutable prepared noises, decoded arrays and episode-bootstrap metrics.
"""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from process.runtime_checks import load_settings, sha256
from process.invert_hil_noise import identity, write_json

ARMS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]


def prepare(cfg):
    import torch
    from process.r1lite_dsrl import R1LiteDSRL
    from process.noise_selection import condition_observation, select_noise_tensor
    torch.set_num_threads(cfg['cpu_threads'])
    os.sched_setaffinity(0, set(cfg['cpu_cpus']))
    out = Path(cfg['output'])
    path = out/'prepared/manifest.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['config_sha256'] != identity(cfg):
            raise ValueError('Prepared evaluation configuration changed')
        return saved
    source = json.loads(Path(cfg['source_manifest']).read_text())
    all_cases = sorted(source['cases'], key=lambda c: c['case_id'])
    indices = np.unique(np.rint(np.linspace(0, len(all_cases)-1,
                            min(cfg['max_windows'], len(all_cases)))).astype(int))
    selected = {all_cases[i]['case_id']: all_cases[i] for i in indices}
    if cfg.get('include_manifest'):
        included = {c['case_id'] for c in json.loads(Path(cfg['include_manifest']).read_text())['cases']}
        selected.update({c['case_id']: c for c in all_cases if c['case_id'] in included})
    cases = [selected[k] for k in sorted(selected)]
    features, references = [], []
    for i, c in enumerate(cases):
        if sha256(c['features']) != c['features_sha256'] or sha256(c['source']) != c['source_sha256']:
            raise ValueError('Evaluation factual inputs changed')
        with np.load(c['features']) as x:
            features.append({k: x[k].copy() for k in x.files if k != 'human_mask'})
        with np.load(c['source']) as x:
            factual = x['reference'].copy()
        rng = np.random.default_rng(cfg['seed'] + i)
        references.append(np.stack([factual] + [rng.standard_normal(factual.shape).astype(np.float32)
                                               for _ in range(cfg['fresh_references'])]))
    nref = 1 + cfg['fresh_references']
    ref = np.stack(references).reshape(-1, 50, 32)
    obs_all = {k: np.repeat(np.stack([f[k] for f in features]), nref, axis=0) for k in features[0]}
    variants = [{'name': f'ref{j}/gaussian', 'reference_index': j} for j in range(nref)]
    variants.append({'name': 'ref0/oracle', 'reference_index': 0})
    values = [np.stack(references)[:, j] for j in range(nref)]
    oracle = []
    oracle_valid = []
    for i, c in enumerate(cases):
        label = Path(cfg['actor_target_root'])/'labels'/f'{c["case_id"]}.json'
        t = json.loads(label.read_text())
        if sha256(t['file']) != t['sha256']:
            raise ValueError('Actor oracle changed')
        with np.load(t['file']) as x:
            oracle.append(x['noise'].copy())
        oracle_valid.append(t['accepted'])
    values.append(np.stack(oracle))
    from process.validate_hil_policy import controls
    rng = np.random.default_rng(cfg['seed'])
    randoms = [[controls(references[i][j], oracle[i]-references[i][0], rng,
                         cfg['random_samples'], cfg['actor_abs_limit']) for j in range(nref)]
               for i in range(len(cases))]
    for j in range(nref):
        for draw in range(cfg['random_samples']):
            variants.append({'name': f'ref{j}/matched_random/sample{draw}', 'reference_index': j})
            values.append(np.stack([x[j][draw] for x in randoms]))
    for name, spec in cfg['models'].items():
        if sha256(spec['checkpoint']) != spec['sha256']:
            raise ValueError('Model checkpoint identity changed')
        saved = torch.load(spec['checkpoint'], map_location='cpu', weights_only=False)
        with R1LiteDSRL(None, None, saved['config'], 'cpu') as agent:
            agent.load_checkpoint(spec['checkpoint'])
            agent.actor.eval()
            generated = []
            with torch.inference_mode(), torch.random.fork_rng(devices=[]):
                for start in range(0, len(ref), cfg['cpu_batch_size']):
                    obs = {k: torch.tensor(x[start:start+cfg['cpu_batch_size']]) for k, x in obs_all.items()}
                    reference = torch.tensor(ref[start:start+cfg['cpu_batch_size']])
                    cond = condition_observation(obs, reference, agent.noise_selection)
                    torch.manual_seed(cfg['seed'] + start)
                    raw = [agent.actor.act(cond, deterministic=True)[0] / agent.config['noise_bound']]
                    raw += [agent.actor.action_log_prob(cond)[0] for _ in range(cfg['actor_samples'])]
                    generated.append(torch.stack([select_noise_tensor(z, reference, agent.noise_selection,
                                      agent.config['noise_bound']) * agent.config['noise_bound'] for z in raw], 1).numpy())
            generated = np.concatenate(generated).reshape(len(cases), nref, 1+cfg['actor_samples'], 50, 32)
            for j in range(nref):
                for draw in range(1+cfg['actor_samples']):
                    label = 'mean' if draw == 0 else f'sample{draw-1}'
                    variants.append({'name': f'ref{j}/{name}/{label}', 'reference_index': j})
                    values.append(generated[:, j, draw])
    noises = np.stack(values, 1)
    critic_values, gradient_cosines = {}, {}
    for name, spec in cfg['models'].items():
        saved = torch.load(spec['checkpoint'], map_location='cpu', weights_only=False)
        with R1LiteDSRL(None, None, saved['config'], 'cpu') as agent:
            agent.load_checkpoint(spec['checkpoint'])
            agent.algorithm.critic.eval()
            scores, gradients = [], []
            for i, c in enumerate(cases):
                obs = {k: torch.tensor(np.repeat(features[i][k][None], len(variants), axis=0)) for k in features[i]}
                refs = torch.tensor(np.stack([references[i][v['reference_index']] for v in variants]))
                with torch.no_grad():
                    score = agent.algorithm._values(agent.algorithm.critic, obs,
                              torch.tensor(noises[i])/agent.config['noise_bound'], reference=refs).mean(1)
                scores.append(score.numpy())
                obs = {k: torch.tensor(features[i][k][None]) for k in features[i]}
                z = torch.tensor(references[i][0][None], requires_grad=True)
                value = agent.algorithm._values(agent.algorithm.critic, obs, z/agent.config['noise_bound'],
                                                 reference=torch.tensor(references[i][0][None])).mean()
                g = torch.autograd.grad(value, z)[0][0, 5:13].detach().numpy().ravel()
                d = (oracle[i]-references[i][0])[5:13].ravel()
                gradients.append(float(g@d/(np.linalg.norm(g)*np.linalg.norm(d)+1e-20)))
            critic_values[name] = np.stack(scores).tolist()
            gradient_cosines[name] = gradients
    prepared = []
    for i, c in enumerate(cases):
        p = out/'prepared'/f'{c["case_id"]}.npz'
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, noises=noises[i], references=references[i], **features[i])
        prepared.append(dict(**c, file=str(p), sha256=sha256(p), oracle_accepted=oracle_valid[i],
                             oracle_edit_rms=float(np.sqrt(np.mean((oracle[i]-references[i][0])**2)))))
    result = dict(config_sha256=identity(cfg), cases=prepared, variants=variants,
                  critic_values=critic_values, gradient_cosines=gradient_cosines,
                  critic_diagnostics_precision='float32_cpu',
                  training_data_not_holdout=True, robot_commands=0, network_updates=0)
    write_json(path, result)
    print(json.dumps(dict(event='evaluation_prepared', windows=len(cases), variants=len(variants))), flush=True)
    return result


def decode_worker(cfg, rank, *, execution_workers=None, recheck_cached=False):
    import torch
    from denserl.training.torch_backend import TorchBackend
    from denserl.training.online_runtime import FrozenOnlineInputs
    from core.app.handlers.imaging import prepare_reference_observation
    specs = execution_workers or [dict(physical_gpu=gpu, torch_threads=cfg['decoder_threads'])
                                  for gpu in cfg['physical_gpus']]
    spec = specs[rank]
    torch.set_num_threads(spec['torch_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(cfg['output'])
    m = json.loads((out/'prepared/manifest.json').read_text())
    # Initialize frozen parameters on the selected GPU to avoid holding a
    # second full FP32 model in host RAM for every parallel worker.
    with torch.device('cuda:0') if spec.get('initialize_on_gpu') else nullcontext():
        backend = TorchBackend(cfg['vla_checkpoint'], assets_dir=cfg['assets_dir'], device='cuda:0',
                               delay=5, seed=cfg['seed'], denoise_steps=cfg['denoise_steps'])
    backend.actor.model.requires_grad_(False)
    torch.cuda.empty_cache()
    write_json(out/f'worker-{rank}-ready.json', dict(pid=os.getpid()))
    norm = json.loads(Path(cfg['norm_stats']).read_text())['norm_stats']['actions']
    scale = (np.asarray(norm['q99'])[ARMS] - np.asarray(norm['q01'])[ARMS] + 1e-6)/2
    checked = False
    for index in range(rank, len(m['cases']), len(specs)):
        c = m['cases'][index]
        target_file = out/'decoded'/f'{c["case_id"]}.npz'
        verify = recheck_cached and not checked and target_file.exists()
        if target_file.exists():
            with np.load(target_file) as x:
                if str(x['config_sha256']) != identity(cfg):
                    raise ValueError('Existing decoded evaluation differs; retain it')
            if not verify:
                continue
        case_started = time.monotonic()
        if sha256(c['file']) != c['sha256'] or sha256(c['source']) != c['source_sha256']:
            raise ValueError('Evaluation source changed')
        with np.load(c['source']) as x:
            data = {k: x[k].copy() for k in x.files}
        with np.load(c['features']) as x:
            human = x['human_mask'].copy()
        with np.load(c['file']) as x:
            noises = x['noises'].copy()
        raw = dict(state=data['state'], prompt=cfg['task'], images={k: dict(encoding='array', data=data[k])
                   for k in ['cam_high', 'cam_left_wrist', 'cam_right_wrist']},
                   _reference_image_transform=dict(convert_bgr_to_rgb=True, height=360, width=640,
                                                   resize_pad=False, image_layout='hwc'))
        obs, _ = backend._transform_obs(FrozenOnlineInputs.flat(prepare_reference_observation(raw)))
        with torch.inference_mode():
            _, mask, kv, _ = backend.actor.prepare_observation(obs)
            d = len(data['original_prefix'])
            prefix = None
            if d:
                prefix = torch.zeros(d, 32, device='cuda:0')
                prefix[:, :14] = torch.tensor(backend.normalize_actions(data['original_prefix']), device='cuda:0')
            predictions = []
            for noise in noises:
                plan = backend.actor.sample_prepared(torch.tensor(noise[None], device='cuda:0'), prefix,
                                                     mask, kv, cfg['denoise_steps'])
                predictions.append(plan[0, d:d+8, ARMS].float().cpu().numpy())
        predictions = np.stack(predictions)
        if verify:
            with np.load(target_file) as saved:
                np.testing.assert_array_equal(predictions, saved['predictions'])
            checked = True
            write_json(out/f'worker-{rank}-equivalence.json', dict(
                case_id=c['case_id'], predictions_bit_exact=True, physical_gpu=spec['physical_gpu'],
                cache_sha256=sha256(target_file), batch_size=1))
            continue
        target_file.parent.mkdir(parents=True, exist_ok=True)
        with target_file.with_suffix('.tmp').open('wb') as stream:
            np.savez_compressed(stream, config_sha256=identity(cfg), predictions=predictions,
                  target=backend.normalize_actions(data['executed_actions'])[:, ARMS], scale=scale,
                  observed=data['executed_mask'], human=human,
                  prefix_last=np.full(12, np.nan) if not d else backend.normalize_actions(data['original_prefix'])[-1, ARMS])
        target_file.with_suffix('.tmp').replace(target_file)
        print(json.dumps(dict(event='evaluation_decoded', gpu=spec['physical_gpu'], worker=rank,
                              case=index, seconds=time.monotonic()-case_started)), flush=True)


def execution_settings(settings):
    """Keep cached numerical inputs fixed while explicitly changing worker allocation."""
    if settings['format'] != 'dsrl_hil_adaptation_decode_execution_v1':
        return settings, [dict(physical_gpu=gpu, cpu_cpus=cpus,
                              torch_threads=settings['decoder_threads'])
                          for gpu, cpus in zip(settings['physical_gpus'], settings['worker_cpus'], strict=True)]
    reference = settings['evaluation_config']
    if sha256(reference['path']) != reference['sha256']:
        raise ValueError('Cached evaluation numerical configuration changed')
    cfg = json.loads(Path(reference['path']).read_text())
    # The immutable reference records historical code. The execution config
    # must bind every numerical input unchanged, and explicitly bind this
    # current evaluator source; no evaluation input is silently skipped.
    evaluator = str(Path(__file__).resolve())
    for path, expected in cfg['inputs_sha256'].items():
        actual = settings['inputs_sha256'].get(path)
        required = sha256(path) if path == evaluator else expected
        if actual != required:
            raise ValueError(f'Execution must preserve the bound evaluation input: {path}')
    workers = settings['workers']
    cpus = [cpu for worker in workers for cpu in worker['cpu_cpus']]
    if (not workers or len(set(cpus)) != len(cpus)
            or any(w['physical_gpu'] not in cfg['physical_gpus'] or w['torch_threads'] < 1
                   or not w['cpu_cpus'] for w in workers)):
        raise ValueError('Explicit disjoint worker CPUs and bound physical GPUs are required')
    return cfg, workers


def action_metrics(prediction, baseline, target, human, observed, scale, prefix_last):
    active = human & observed
    error = (prediction-target)*scale
    base_error = (baseline-target)*scale
    delta = (prediction-baseline)*scale
    return dict(sse=float((error[active]**2).sum()), baseline_sse=float((base_error[active]**2).sum()),
        count=int(active.sum()*len(scale)), full_sse=float((error[observed]**2).sum()),
        full_baseline_sse=float((base_error[observed]**2).sum()),
        full_count=int(observed.sum()*len(scale)),
        nonhuman_sse=float((error[observed & ~human]**2).sum()),
        nonhuman_baseline_sse=float((base_error[observed & ~human]**2).sum()),
        nonhuman_count=int((observed & ~human).sum()*len(scale)),
        edit_rms=float(np.sqrt(np.mean(delta[observed]**2))), edit_max=float(abs(delta[observed]).max()),
        boundary_max=None if not np.isfinite(prefix_last).all() else float(abs((prediction[0]-prefix_last)*scale).max()),
        step_max=float(abs(np.diff(prediction[:int(observed.sum())], axis=0)*scale).max()) if observed.sum()>1 else 0.)


def analyze(cfg):
    out = Path(cfg['output'])
    m = json.loads((out/'prepared/manifest.json').read_text())
    collected = {}
    for c in m['cases']:
        with np.load(out/'decoded'/f'{c["case_id"]}.npz') as x:
            for j, variant in enumerate(m['variants']):
                if variant['name'].endswith('/oracle') and not c['oracle_accepted']:
                    continue
                base = x['predictions'][variant['reference_index']]
                v = action_metrics(x['predictions'][j], base, x['target'], x['human'], x['observed'], x['scale'], x['prefix_last'])
                # Pool stochastic draws before episode bootstrap; not independent observations.
                name = variant['name'].split('/sample')[0]+'/stochastic' if '/sample' in variant['name'] else variant['name']
                collected.setdefault(name, []).append(dict(episode=c['episode_id'], case_id=c['case_id'], **v))
    summary = {}
    for name, rows in collected.items():
        sse, base, count = (sum(r[k] for r in rows) for k in ['sse', 'baseline_sse', 'count'])
        episodes = sorted({r['episode'] for r in rows})
        sums = np.array([[sum(r[k] for r in rows if r['episode'] == e) for k in ['sse', 'baseline_sse']] for e in episodes])
        rng = np.random.default_rng(cfg['seed'])
        draws = sums[rng.integers(len(sums), size=(cfg['bootstrap_draws'], len(sums)))].sum(1)
        improvements = 100*(1-draws[:, 0]/np.maximum(draws[:, 1], 1e-30))
        summary[name] = dict(human_rmse_rad=float(np.sqrt(sse/max(count, 1))),
            gaussian_human_rmse_rad=float(np.sqrt(base/max(count, 1))),
            human_mse_improvement_pct=100*(1-sse/max(base, 1e-30)),
            episode_bootstrap95_pct=np.quantile(improvements, [.025, .975]).tolist(),
            episodes=len(episodes), windows=len({r['case_id'] for r in rows}), human_coordinates=count,
            action_edit_max_rad=max(r['edit_max'] for r in rows))
        for scope in ('full', 'nonhuman'):
            total, reference_total, coordinates = (sum(r[f'{scope}_{k}'] for r in rows)
                                                    for k in ('sse', 'baseline_sse', 'count'))
            summary[name][scope+'_action_error'] = (dict(
                rmse_rad=float(np.sqrt(total/coordinates)),
                gaussian_rmse_rad=float(np.sqrt(reference_total/coordinates)),
                mse_improvement_pct=100*(1-total/max(reference_total, 1e-30)),
                coordinates=coordinates) if coordinates else None)
        for k in ['boundary_max', 'step_max', 'edit_rms']:
            a = [r[k] for r in rows if r[k] is not None]
            summary[name][k+'_quantiles50_95_max'] = np.quantile(a, [.5, .95, 1]).tolist() if a else []
    report = dict(scope='training_data_not_holdout; action errors are not closed-loop task success',
                  config_sha256=identity(cfg), windows=len(m['cases']), summary=summary,
                  critic_diagnostics_precision='float32_cpu',
                  robot_commands=0, network_updates=0)
    oracle = [i for i, c in enumerate(m['cases'])
              if c['oracle_accepted'] and c['oracle_edit_rms'] > 1e-8]
    names = [v['name'] for v in m['variants']]
    t = names.index('ref0/oracle')
    randoms = [i for i, name in enumerate(names) if name.startswith('ref0/matched_random/')]
    report['critic_diagnostics'] = {}
    for name, scores in m['critic_values'].items():
        a = np.asarray(scores)[oracle]
        g = np.asarray(m['gradient_cosines'][name])[oracle]
        report['critic_diagnostics'][name] = dict(feasible_oracle_windows=len(oracle),
            excludes_zero_delta_ties=True,
            oracle_lt_gaussian=float((a[:, t] < a[:, 0]).mean()),
            oracle_lt_matched_random=float((a[:, t, None] < a[:, randoms]).mean()),
            cost_gradient_cosine_to_oracle_mean=float(g.mean()),
            gradient_points_toward_expert_fraction=float((g < 0).mean()))
    write_json(out/'per_window.json', collected)
    write_json(out/'report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--cpu-only', action='store_true')
    parser.add_argument('--worker-rank', type=int)
    args = parser.parse_args()
    execution = load_settings(args.config)
    cfg, specs = execution_settings(execution)
    if args.worker_rank is not None:
        rank = args.worker_rank
        os.environ.update(CUDA_VISIBLE_DEVICES=str(specs[rank]['physical_gpu']), EXPO_COMPILE_MODE='', EXPO_COMPILE_PREFIX='0')
        os.sched_setaffinity(0, set(specs[rank]['cpu_cpus']))
        sys.path[:0] = [str(Path(cfg['dense_root'])/'src'), str(Path(cfg['dense_root'])/'client/src')]
        decode_worker(cfg, rank, execution_workers=specs,
                      recheck_cached=execution.get('recheck_cached', False))
        return
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if args.cpu_only:
        prepare(cfg)
        return
    # Replay/model preparation has a substantial CPU heap. Release the whole
    # preparation process before loading either frozen VLA decoder.
    if execution['format'] == 'dsrl_hil_adaptation_decode_execution_v1':
        cached = json.loads((Path(cfg['output'])/'prepared/manifest.json').read_text())
        if cached['config_sha256'] != identity(cfg):
            raise ValueError('Prepared numerical evaluation identity changed')
    else:
        subprocess.run([sys.executable, '-m', 'process.evaluate_hil_adaptation',
                        '--config', str(args.config.resolve()), '--cpu-only'], check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
    workers = []
    try:
        for rank, spec in enumerate(specs):
            if execution.get('minimum_startup_available_gib'):
                memory = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
                available = int(memory['MemAvailable'].split()[0])/1024**2
                if available < execution['minimum_startup_available_gib']:
                    raise RuntimeError(f'Insufficient host memory for another decoder: {available:.1f}GiB')
            worker = subprocess.Popen([cfg['runtime_python'], '-m', 'process.evaluate_hil_adaptation',
                      '--config', str(args.config.resolve()), '--worker-rank', str(rank)],
                      env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(spec['physical_gpu'])))
            workers.append(worker)
            marker = Path(cfg['output'])/f'worker-{rank}-ready.json'
            while not marker.exists() or json.loads(marker.read_text())['pid'] != worker.pid:
                if worker.poll() is not None or any(w.poll() not in (None, 0) for w in workers):
                    raise RuntimeError('Decoder worker failed during startup; retain existing caches')
                time.sleep(.2)
        while any(w.poll() is None for w in workers):
            codes = [w.poll() for w in workers]
            if any(code is not None and code != 0 for code in codes):
                raise RuntimeError(f'Evaluation failed; retain caches: {codes}')
            time.sleep(.2)
        if any(w.returncode for w in workers):
            raise RuntimeError(f'Evaluation failed; retain caches: {[w.returncode for w in workers]}')
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        for worker in workers:
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
    analyze(cfg)


if __name__ == '__main__':
    main()
