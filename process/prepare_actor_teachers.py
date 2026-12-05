"""Find feasible actor-noise targets for recorded expert H8 commands.

Optimize only the configured noise window through the frozen VLA, then validate
each candidate with the serving batch1 decoder. These imitation targets never
replace a factual RL action, cost, observation or successor.
Input: --config binding admitted behavior data, correction sources and solver budget.
Output: per-window targets, acceptance/error metrics and a separately annotated dataset.
"""
import argparse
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


def project_actor_noise(noise, reference, selection):
    """Use the deployed actor's single projection implementation for this solve."""
    from process.noise_selection import select_noise_tensor
    return select_noise_tensor((noise-reference) / selection['max_delta_abs'], reference,
                               selection, noise_bound=1.)


def prepare(cfg):
    import torch
    out = Path(cfg['output'])
    saved = out/'prepared/manifest.json'
    if saved.exists():
        manifest = json.loads(saved.read_text())
        if manifest['config_sha256'] != identity(cfg):
            raise ValueError('Actor target preparation configuration changed')
        return manifest
    data = torch.load(cfg['data_checkpoint'], map_location='cpu', weights_only=False)
    rows = {(r.episode_id, r.step_in_episode): r for r in data['demo_replay']}
    roots = {Path(x['factual_episode']).parent.name: Path(x['factual_episode'])
             for x in data['metadata']['fixed_data_sources'] if 'factual_episode' in x}
    legacy = json.loads(Path(cfg['legacy_source_manifest']).read_text())
    files = {(c['episode_id'], c['step_in_episode']): Path(c['file']) for c in legacy['cases']}
    recorded_hashes = {(c['episode_id'], c['step_in_episode']): c['sha256'] for c in legacy['cases']}
    for root in cfg['additional_source_roots']:
        for path in Path(root).glob('*/hil-inversion/sources/*.npz'):
            episode, step = path.stem.rsplit('-', 1)
            key = episode, int(step)
            if key in files:
                raise ValueError('Duplicate prepared correction source')
            files[key] = path
    cases, missing, facts = [], [], {}
    for key, row in rows.items():
        if key not in files:
            missing.append(dict(episode_id=key[0], step_in_episode=key[1]))
            continue
        source = files[key]
        if key in recorded_hashes and sha256(source) != recorded_hashes[key]:
            raise ValueError('Original prepared correction source no longer matches its recorded SHA')
        episode, step = key
        if episode not in facts:
            facts[episode] = torch.load(roots[episode], map_location='cpu', weights_only=False)
        original = facts[episode][step]
        start = int(original.frame_indices[0]) - 1
        with np.load(source, allow_pickle=False) as x:
            observed = x['executed_mask'].copy()
            np.testing.assert_array_equal(x['state'], row.obs['state'])
            delay = len(x['original_prefix'])
            if delay not in (0, 5):
                raise ValueError('Unknown recorded RTC prefix length')
            np.testing.assert_array_equal(x['reference'], row.info['noise_reference'])
            np.testing.assert_allclose(x['recorded_selected'], row.action * data['config']['noise_bound'],
                                       rtol=1e-6, atol=1e-6)
            executed = x['executed_actions'].copy()
        human = np.zeros(8, bool)
        for i in np.flatnonzero(observed):
            with np.load(roots[episode].parent/f'cost-command-{start+delay+i:06d}.npz') as f:
                human[i] = bool(f['human_active']) or bool(np.any(f['human_delta_raw']))
                np.testing.assert_allclose(f['executed_action'][ARMS], executed[i, ARMS],
                                           rtol=0, atol=1e-6)
        case_id = f'{episode}-{step:06d}'
        path = out/'prepared'/f'{case_id}.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, human_mask=human, **row.obs)
        cases.append(dict(case_id=case_id, episode_id=episode, step_in_episode=step,
                          source=str(source), source_sha256=sha256(source),
                          features=str(path), features_sha256=sha256(path), prefix_length=delay))
    manifest = dict(config_sha256=identity(cfg), cases=cases, missing_sources=missing,
                    total_hil_windows=len(rows), solver_windows=len(cases),
                    rl_actions_changed=False, rl_costs_changed=False,
                    actor_only=True, data_checkpoint_sha256=sha256(cfg['data_checkpoint']))
    write_json(saved, manifest)
    print(json.dumps(dict(event='actor_sources_prepared', total_hil=len(rows),
                          solver_cases=len(cases), missing_sources=len(missing))), flush=True)
    return manifest


def solve(cfg, rank, *, backend=None):
    import torch
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
    from denserl.training.torch_backend import TorchBackend
    from denserl.training.online_runtime import FrozenOnlineInputs
    from core.app.handlers.imaging import prepare_reference_observation
    from process.noise_selection import load_noise_selection, edit_window
    from process.noise_inversion import decode_euler, refine_noise_batch, batch_fit

    out = Path(cfg['output'])
    manifest = json.loads((out/'prepared/manifest.json').read_text())
    selection = load_noise_selection(cfg['noise_selection_config'])
    if edit_window(selection) is None:
        raise ValueError('The solver requires the actual deployed actor window configuration')
    torch.set_num_threads(cfg['torch_num_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if backend is None:
        backend = TorchBackend(cfg['vla_checkpoint'], assets_dir=cfg['assets_dir'], device='cuda:0',
                               delay=5, seed=cfg['seed'], denoise_steps=cfg['denoise_steps'])
    backend.actor.model.requires_grad_(False)
    norm = json.loads(Path(cfg['norm_stats']).read_text())['norm_stats']['actions']
    scale = torch.tensor((np.asarray(norm['q99'])[ARMS] - np.asarray(norm['q01'])[ARMS] + 1e-6) / 2,
                         device='cuda:0', dtype=torch.float32)
    write_json(out/f'worker-{rank}-ready.json', dict(pid=os.getpid()))
    cases = manifest['cases'][rank::len(cfg['physical_gpus'])]
    pending = []
    for c in cases:
        if sha256(c['source']) != c['source_sha256'] or sha256(c['features']) != c['features_sha256']:
            raise ValueError('Actor-target cache source changed')
        path = out/'labels'/f'{c["case_id"]}.json'
        if path.exists():
            old = json.loads(path.read_text())
            if old['config_sha256'] != identity(cfg) or sha256(old['file']) != old['sha256']:
                raise ValueError('Existing actor target cache differs; retain it for inspection')
        else:
            pending.append(c)
    groups = {}
    for c in pending:
        groups.setdefault(c['prefix_length'], []).append(c)
    batches = [group[offset:offset+cfg['batch_size']] for group in groups.values()
               for offset in range(0, len(group), cfg['batch_size'])]
    completed = 0
    for batch in batches:
        sources, contexts, human = [], [], []
        for c in batch:
            if sha256(c['source']) != c['source_sha256'] or sha256(c['features']) != c['features_sha256']:
                raise ValueError('Actor target factual source changed')
            with np.load(c['source']) as x:
                data = {k: x[k].copy() for k in x.files}
            with np.load(c['features']) as x:
                human.append(x['human_mask'].copy())
            sources.append(data)
            raw = dict(state=data['state'], prompt=cfg['task'],
                       images={k: dict(encoding='array', data=data[k]) for k in
                               ['cam_high', 'cam_left_wrist', 'cam_right_wrist']},
                       _reference_image_transform=dict(convert_bgr_to_rgb=True, height=360, width=640,
                                                       resize_pad=False, image_layout='hwc'))
            obs, _ = backend._transform_obs(FrozenOnlineInputs.flat(prepare_reference_observation(raw)))
            with torch.no_grad():
                contexts.append(backend.actor.prepare_observation(obs))
        n = len(batch)
        masks = [c[1] for c in contexts]
        caches = [c[2] for c in contexts]
        mask = torch.cat(masks)
        kv = type(caches[0]).from_batch_splits(caches)
        suffix_pad = torch.ones(n, 50, device='cuda:0', dtype=torch.bool)
        suffix_att = torch.zeros(n, 50, device='cuda:0', dtype=torch.int64)
        suffix_att[:, 0] = 1
        attention = torch.cat([mask[:, None, :].expand(n, 50, -1),
                               make_att_2d_masks(suffix_pad, suffix_att)], dim=2)
        attention = backend.actor.model._prepare_attention_masks_4d(attention)
        positions = mask.sum(-1)[:, None] + suffix_pad.cumsum(-1) - 1
        reference = torch.tensor(np.stack([s['reference'] for s in sources]), device='cuda:0')
        original = torch.tensor(np.stack([s['recorded_selected'] for s in sources]), device='cuda:0')
        delay = batch[0]['prefix_length']
        prefix = None
        if delay:
            prefix = torch.zeros(n, delay, 32, device='cuda:0')
            prefix[:, :, :14] = torch.tensor(backend.normalize_actions(np.stack([s['original_prefix'] for s in sources])), device='cuda:0')
        target = torch.tensor(backend.normalize_actions(np.stack([s['executed_actions'] for s in sources]))[:, :, ARMS], device='cuda:0')
        observed = torch.tensor(np.stack([s['executed_mask'] for s in sources]), device='cuda:0', dtype=torch.bool)
        human_t = torch.tensor(np.stack(human), device='cuda:0') & observed
        weights = torch.where(human_t, 1., cfg['unmodified_weight']).sqrt()[:, :, None]
        start, end = edit_window(selection)

        def project(z):
            return project_actor_noise(z, reference, selection)

        def decode(z):
            value, _ = decode_euler(lambda x, t: backend.actor._denoise_step_traced(
                x, t, kv, attention, positions), project(z), prefix, cfg['denoise_steps'])
            return value[:, delay:delay+8, ARMS] * scale * weights

        with torch.no_grad():
            candidates = [reference, project(original)]
            losses = [torch.where(observed[..., None], (decode(z)-target*scale*weights).square(), 0).sum((1, 2))
                      for z in candidates]
            initial = torch.where((losses[1] < losses[0])[:, None, None], candidates[1], candidates[0])
        best, counts = refine_noise_batch(decode, initial, target*scale*weights, torch.ones_like(scale), observed,
                                          iterations=cfg['iterations'], learning_rate=cfg['learning_rate'],
                                          fit_thresholds=dict(max_rmse_rad=0., max_error_rad=0.))
        best = project(best).detach()
        for i, c in enumerate(batch):
            file = out/'labels'/f'{c["case_id"]}.npz'
            if file.exists():
                raise ValueError('Incomplete existing target file retained; do not overwrite it')
            with torch.no_grad():
                def serial(z):
                    return backend.actor.sample_prepared(z[None], None if prefix is None else prefix[i], masks[i], caches[i],
                                                         cfg['denoise_steps'])[0, delay:delay+8, ARMS].float()
                recorded = serial(original[i])
                recorded_target = torch.tensor(backend.normalize_actions(sources[i]['recorded_actions'])[:, ARMS], device='cuda:0')
                source_ok = bool(batch_fit(recorded[None], recorded_target[None], scale,
                                          torch.ones(1, 8, device='cuda:0', dtype=torch.bool), cfg['source_fit'])[2][0])
                proposals = [reference[i], initial[i], best[i]]
                predictions = [serial(z) for z in proposals]
                errors = [(p-target[i])*scale for p in predictions]
                full = [float(e[observed[i]].square().mean()) for e in errors]
                hm = human_t[i] if human_t[i].any() else observed[i]
                herror = [float(e[hm].square().mean()) for e in errors]
                eligible = [j for j in range(len(proposals)) if
                            full[j] <= full[0] + cfg['max_unmodified_mse_increase']
                            and herror[j] < herror[0] - cfg['minimum_mse_gain']
                            and herror[j] <= herror[0] * (1 - cfg['minimum_relative_gain'])]
                chosen = min(eligible, key=lambda j: herror[j]) if eligible else 0
                reference_fit = bool(batch_fit(predictions[0][None], target[i][None], scale,
                                                hm[None], cfg['reference_fit'])[2][0])
                noise = proposals[chosen].cpu().numpy()
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.with_suffix('.tmp').open('wb') as stream:
                np.savez_compressed(stream, noise=noise, reference=reference[i].cpu().numpy(),
                                    predicted_normalized=predictions[chosen].cpu().numpy(),
                                    target_normalized=target[i].cpu().numpy(), observed=observed[i].cpu().numpy(),
                                    human_mask=human_t[i].cpu().numpy(), scale=scale.cpu().numpy())
            file.with_suffix('.tmp').replace(file)
            result = dict(**c, kind='bounded_actor_imitation_target_v1', actor_only=True,
                          C_target_eligible=False, config_sha256=identity(cfg),
                          accepted=bool(source_ok and (chosen != 0 or reference_fit)), source_fit_passed=source_ok,
                          reference_human_fit_passed=reference_fit,
                          target_role='improving_feasible_noise' if chosen != 0 else 'expert_already_matches_reference',
                          baseline_mse_rad2=full[0], target_mse_rad2=full[chosen],
                          baseline_human_mse_rad2=herror[0], target_human_mse_rad2=herror[chosen],
                          human_steps=int(human_t[i].sum()), observed_steps=int(observed[i].sum()),
                          optimization_steps=int(counts[i]), file=str(file), sha256=sha256(file))
            write_json(file.with_suffix('.json'), result)
        completed += len(batch)
        print(json.dumps(dict(event='bounded_actor_batch', gpu=cfg['physical_gpus'][rank],
                              completed=completed, total=len(pending),
                              max_allocated_bytes=torch.cuda.max_memory_allocated())), flush=True)
    write_json(out/f'worker-{rank}-done.json', dict(done=True))


def assemble(cfg):
    import torch
    from process.dsrl_learner import atomic_save
    out = Path(cfg['output'])
    if (out/'dataset.pt').exists():
        if (out/'manifest.json').exists():
            previous = json.loads((out/'manifest.json').read_text())
            if previous['config_sha256'] == identity(cfg) and sha256(out/'dataset.pt') == previous['dataset_sha256']:
                return
        raise ValueError('Existing assembled dataset retained; do not overwrite it')
    m = json.loads((out/'prepared/manifest.json').read_text())
    results = [json.loads((out/'labels'/f'{c["case_id"]}.json').read_text()) for c in m['cases']]
    labels = {(c['episode_id'], c['step_in_episode']): c for c in results if c['accepted']}
    data = torch.load(cfg['data_checkpoint'], map_location='cpu', weights_only=False)
    for pool in ['replay', 'demo_replay']:
        for row in data[pool]:
            key = row.episode_id, row.step_in_episode
            if key not in labels:
                continue
            label = labels[key]
            if sha256(label['file']) != label['sha256']:
                raise ValueError('Actor target changed before dataset assembly')
            with np.load(label['file']) as x:
                noise = x['noise'].copy()
            row.info = dict(row.info, actor_teacher=dict(kind=label['kind'], accepted=True, noise=noise,
                                                        file=label['file'], sha256=label['sha256'],
                                                        C_target_eligible=False))
    data['metadata']['actor_teacher_provenance'] = dict(config_sha256=identity(cfg), source=cfg['data_checkpoint'])
    atomic_save(data, out/'dataset.pt')
    write_json(out/'manifest.json', dict(config_sha256=identity(cfg), total_hil_windows=m['total_hil_windows'],
               solver_windows=len(results), missing_sources=m['missing_sources'], accepted=len(labels),
               source_fit_failed=sum(not x['source_fit_passed'] for x in results), cases=results,
               data_checkpoint=str(out/'dataset.pt'), dataset_sha256=sha256(out/'dataset.pt'),
               rl_actions_changed=False, rl_costs_changed=False, robot_commands=0, network_updates=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--worker-rank', type=int)
    args = p.parse_args()
    cfg = load_settings(args.config)
    if args.worker_rank is not None:
        rank = args.worker_rank
        os.environ.update(CUDA_VISIBLE_DEVICES=str(cfg['physical_gpus'][rank]),
                          EXPO_COMPILE_MODE='', EXPO_COMPILE_PREFIX='0')
        os.sched_setaffinity(0, set(cfg['worker_cpus'][rank]))
        sys.path[:0] = [str(Path(cfg['dense_root'])/'src'), str(Path(cfg['dense_root'])/'client/src')]
        solve(cfg, rank)
        return
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.sched_setaffinity(0, set(cfg['cpu_cpus']))
    prepare(cfg)
    workers, out = [], Path(cfg['output'])
    for rank, gpu in enumerate(cfg['physical_gpus']):
        worker = subprocess.Popen([cfg['runtime_python'], '-m', 'process.prepare_actor_teachers',
                                   '--config', str(args.config.resolve()), '--worker-rank', str(rank)],
                                  env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
        workers.append(worker)
        marker = out/f'worker-{rank}-ready.json'
        while not marker.exists() or json.loads(marker.read_text())['pid'] != worker.pid:
            if worker.poll() is not None:
                raise RuntimeError('Actor-target worker exited during startup; retain caches')
            time.sleep(.2)
    codes = [w.wait() for w in workers]
    if any(codes):
        raise RuntimeError(f'Actor-target workers failed; retain caches: {codes}')
    assemble(cfg)


if __name__ == '__main__':
    main()
