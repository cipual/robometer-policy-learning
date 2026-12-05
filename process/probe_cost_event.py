"""Check frozen VLA and stage-free noise actor on recorded observations.

Measure the actual prefix0/prefix5 inference path without publishing actions or
creating online replay. Input: --config with source files and a training config.
Output: source-bound observations, action checks and cold/warm RPC timings.
"""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from process.runtime_checks import load_settings, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    path = parser.parse_args().config
    cfg = json.loads(path.read_text())
    for source, expected in cfg['sources_sha256'].items():
        if sha256(source) != expected:
            raise ValueError(f'Recorded probe source changed: {source}')
    settings = load_settings(cfg['train_config'])
    os.environ['CUDA_VISIBLE_DEVICES'] = str(settings['physical_gpu'])
    import cv2
    import pyarrow.parquet as pq
    import torch
    from process.frozen_vla_client import FrozenVLAClient
    from process.r1lite_dsrl import R1LiteNoisePolicy

    torch.set_num_threads(settings['torch_num_threads'])
    torch.manual_seed(cfg['seed'])
    rows = pq.read_table(cfg['parquet']).to_pylist()
    frames = {}
    for key, video in cfg['videos'].items():
        capture = cv2.VideoCapture(video)
        try:
            images = []
            for _ in range(max(cfg['frame_indices'])+1):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f'Incomplete recorded camera: {key}')
                images.append(frame)
            frames[key] = images
        finally:
            capture.release()

    def observation(index):
        return dict(state=np.asarray(rows[index]['observations.state.qpos'], np.float32),
            images={key: dict(encoding='array', data=images[index]) for key, images in frames.items()},
            prompt=settings['task'], _reference_image_transform=dict(convert_bgr_to_rgb=True,
            height=360, width=640, resize_pad=False, image_layout='hwc'))

    frozen = FrozenVLAClient(settings['vla_host'], settings['vla_port'])
    policy = R1LiteNoisePolicy(frozen.infer, settings['learner'], 'cuda:0')
    timings = []
    prefix = np.empty((0,14), np.float32)
    try:
        # The first two calls warm prefix0 Gaussian and prefix5 actor shapes.
        sequence = [('cold_prefix0', 0, True), ('cold_prefix5', 3, False)]
        warm_indices = cfg['frame_indices'][2:2+cfg['timing_samples']]
        if len(warm_indices) != cfg['timing_samples'] or len(set(warm_indices)) != len(warm_indices):
            raise ValueError('Warm timings require distinct recorded sources')
        sequence += [('warm_prefix5', index, False) for index in warm_indices]
        for label, index, gaussian in sequence:
            print(json.dumps(dict(phase=label, status='running')), flush=True)
            raw = observation(index)
            started = time.perf_counter()
            features, token = frozen.prepare(raw, prefix=prefix)
            prepared = time.perf_counter()
            actions, noise, proposals = policy.select_chunk(dict(dsrl_context_id=token), features,
                                                             warmup=gaussian)
            torch.cuda.synchronize()
            ended = time.perf_counter()
            for key, size in settings['learner']['features'].items():
                if features[key].shape != (size,) or not np.isfinite(features[key]).all():
                    raise ValueError(f'Invalid real feature: {key}')
            if actions.shape != (8,14) or not np.isfinite(actions).all() or not np.isfinite(noise).all():
                raise ValueError('Invalid noise/action shape or values')
            np.testing.assert_array_equal(actions[:,[6,13]], proposals['baseline_actions'][:,[6,13]])
            if gaussian:
                np.testing.assert_array_equal(actions, proposals['baseline_actions'])
            prefix = actions[3:8].copy()
            record = dict(phase=label, feature_prepare_ms=(prepared-started)*1000,
                actor_decode_ms=(ended-prepared)*1000,
                total_ms=(ended-started)*1000, started_at=started, finished_at=ended)
            timings.append(record)
            print(json.dumps(record), flush=True)
    finally:
        frozen.client._ws.close()
    warm = [row['total_ms'] for row in timings if row['phase']=='warm_prefix5']
    report = dict(format='dsrl_cost_event_service_probe_v1', robot_connected=False,
        online_training_data=False, scope=cfg['scope'], config_sha256=sha256(path),
        sources_sha256=cfg['sources_sha256'], physical_gpu=settings['physical_gpu'],
        vla_metadata=frozen.metadata, timings=timings, rtc_deadline_ms=settings['rtc_deadline_s']*1000,
        warm_within_deadline=max(warm)<settings['rtc_deadline_s']*1000,
        warm_mean_ms=float(np.mean(warm)), warm_max_ms=max(warm))
    output = Path(cfg['output'])
    output.mkdir(parents=True, exist_ok=True)
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(output/'report.json', flush=True)
    if not report['warm_within_deadline']:
        raise RuntimeError('Real VLA/actor inference exceeds the configured RTC deadline')


if __name__ == '__main__':
    main()
