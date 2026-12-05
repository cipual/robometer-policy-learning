"""Measure the causal effect of noise choice and calibrate local noise edits on recordings.

Input: --config binding a saved actor, recorded sources, Gaussian seeds and radii.
Output: matched-observation/prefix decode comparisons and timings; no robot or updates.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from process.noise_selection import (FORMAT, condition_observation, select_noise_numpy, uses_noise_delta)
from process.runtime_checks import load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    cfg = load_settings(parser.parse_args().config)
    import cv2
    import pyarrow.parquet as pq
    import torch
    from process.frozen_vla_client import FrozenVLAClient
    from process.r1lite_dsrl import R1LiteNoisePolicy

    torch.set_num_threads(cfg['torch_num_threads'])
    settings = json.loads(Path(cfg['train_config']).read_text())
    checkpoint = torch.load(cfg['checkpoint'], map_location='cpu', weights_only=False)
    policy = R1LiteNoisePolicy(None, settings['learner'], 'cpu')
    policy.actor.load_state_dict(checkpoint['components']['actor'])
    frozen = FrozenVLAClient(settings['vla_host'], settings['vla_port'])
    table = pq.read_table(cfg['parquet'])
    indices = sorted({i for segment in cfg['segments'] for i in segment})
    rows = {i: table.slice(i, 1).to_pylist()[0] for i in indices}
    frames = {}
    for key, path in cfg['videos'].items():
        capture = cv2.VideoCapture(path)
        frames[key] = {}
        try:
            for i in range(max(indices) + 1):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError('Missing recorded camera source')
                if i in rows:
                    frames[key][i] = frame
        finally:
            capture.release()
    norm = json.loads(Path(cfg['norm_stats']).read_text())
    norm = norm.get('norm_stats', norm)['actions']
    scale = (np.asarray(norm['q99'])[:14] - np.asarray(norm['q01'])[:14] + 1e-6) / 2
    offset = np.asarray(norm['q01'])[:14]
    residual_model = json.loads(Path(cfg['residual_reference_config']).read_text())['model']
    residual_scale = residual_model['actor_motion_budget']
    arms = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    cases = []
    try:
        for seed in cfg['seeds']:
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            for segment in cfg['segments']:
                prefix = np.empty((0, 14), np.float32)
                for index in segment:
                    state = np.asarray(rows[index]['observations.state.qpos'], np.float32)
                    obs = dict(state=state, images={k: dict(encoding='array', data=v[index])
                        for k, v in frames.items()}, prompt=settings['task'],
                        _reference_image_transform=dict(convert_bgr_to_rgb=True, height=360,
                            width=640, resize_pad=False, image_layout='hwc'))
                    reference = rng.standard_normal((50, 32)).astype(np.float32)

                    def decode(noise):
                        started = time.perf_counter()
                        features, token = frozen.prepare(obs, prefix=prefix)
                        reply = frozen.infer(dict(dsrl_context_id=token), noise=noise, baseline_noise=reference)
                        return features, reply, (time.perf_counter() - started) * 1000

                    features, base_reply, _ = decode(reference)
                    baseline = base_reply['actions']
                    with torch.inference_mode():
                        actor_obs = condition_observation({k: torch.tensor(v[None]) for k, v in features.items()},
                                                          torch.tensor(reference[None]), policy.noise_selection)
                        proposal = policy.actor.act(actor_obs)[0][0].numpy()
                    normalized = (baseline - offset) / scale - 1
                    anchor = (state - offset) / scale - 1
                    movement = np.abs(normalized - np.vstack([anchor, normalized[:-1]]))
                    residual = np.clip(movement * residual_scale['gain'],
                        residual_scale['min_normalized'], residual_model['edit_limit'])
                    measurements = []
                    for radius in [None, *cfg['radii']]:
                        if radius is None:
                            selected = (reference + proposal / settings['learner']['noise_bound'] *
                                        policy.noise_selection['max_delta_abs']
                                        if uses_noise_delta(policy.noise_selection) else proposal)
                        else:
                            selection = dict(policy.noise_selection or dict(format=FORMAT), **radius)
                            selected = select_noise_numpy(proposal, reference, selection, settings['learner']['noise_bound'])
                        _, reply, duration = decode(selected)
                        action = reply['actions']
                        delta = (action - baseline)[:, arms]
                        norm_delta = delta / scale[arms]
                        measurements.append(dict(kind='unconstrained' if radius is None else 'local_noise',
                            radius=radius, noise_delta_rms=float(np.sqrt(np.mean((selected - reference) ** 2))),
                            noise_delta_max=float(np.abs(selected - reference).max()),
                            action_delta_max_rad=float(np.abs(delta).max()),
                            action_delta_rms_rad=float(np.sqrt(np.mean(delta ** 2))),
                            action_delta_normalized_rms=float(np.sqrt(np.mean(norm_delta ** 2))),
                            residual_envelope_normalized_rms=float(np.sqrt(np.mean(residual[:, arms] ** 2))),
                            max_residual_envelope_ratio=float((np.abs(norm_delta) / residual[:, arms]).max()),
                            request_ms=duration))
                    _, repeated, _ = decode(reference)
                    case = dict(seed=seed, frame_index=index, prefix_length=len(prefix),
                        repeated_gaussian_max_error=float(np.abs(repeated['actions'] - baseline).max()),
                        measurements=measurements)
                    cases.append(case)
                    print(json.dumps(case), flush=True)
                    prefix = baseline[3:8].copy()
    finally:
        frozen.client._ws.close()
    report = dict(scope='Matched recorded observations and fixed prefixes; noise-only constraints; '
                       'residual budgets are offline scale references, never runtime action gates.',
                  robot_actions_published=0, optimizer_updates=0,
                  actor_updates=checkpoint['cost_actor_updates'], critic_updates=checkpoint['updates'],
                  cases=cases)
    output = Path(cfg['output'])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(output / 'report.json', flush=True)


if __name__ == '__main__':
    main()
