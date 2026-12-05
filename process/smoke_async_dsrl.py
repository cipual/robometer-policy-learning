"""Measure separated rollout/learner and reward RPC with two isolated SAC updates.

Input: --config naming a trusted checkpoint, recorded probe and debug output.
Output: timing/report and engineering checkpoints. No robot is connected; these
updates and copied transitions never enter the online experiment's learner.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    cfg = json.loads(parser.parse_args().config.read_text())
    settings = json.loads(Path(cfg['train_config']).read_text())
    os.environ['CUDA_VISIBLE_DEVICES'] = str(settings['physical_gpu'])
    import cv2
    import pyarrow.parquet as pq
    import torch
    from process.dsrl_learner import LearnerProcess, atomic_save
    from process.frozen_vla_client import FrozenVLAClient
    from process.reward_client import RewardClient
    from process.r1lite_dsrl import R1LiteNoisePolicy, NoiseTransition

    torch.set_num_threads(settings['torch_num_threads'])
    output = Path(cfg['output'])
    output.mkdir(parents=True, exist_ok=True)
    settings.update(output=str(output), updates_per_transition=1, log_every=1)
    settings['execution']['actor_publish_updates'] = 1
    source = torch.load(cfg['checkpoint'], map_location='cpu', weights_only=False)
    source['metadata'] = dict(source['metadata'],
        config_sha256=hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(),
        wandb_run_id=None)
    resume = output / 'ckpt' / 'engineering-source.pt'
    atomic_save(source, resume)
    atomic_save({key: source[key] for key in ('environment_steps','prior_rng','torch_rng','cuda_rng')},
                output / 'rollout-state.pt')
    probe = json.loads(Path(cfg['probe_config']).read_text())
    rows = pq.read_table(probe['parquet']).to_pylist()
    images = {}
    for key, path in probe['videos'].items():
        capture = cv2.VideoCapture(path)
        try:
            ok, frame = capture.read()
            if not ok:
                raise ValueError('Missing recorded probe image')
            images[key] = dict(encoding='array', data=frame)
        finally:
            capture.release()
    obs = dict(state=np.asarray(rows[0]['observations.state.qpos'], np.float32), images=images,
               prompt=probe['task'], _reference_image_transform=dict(convert_bgr_to_rgb=True,
               height=360,width=640,resize_pad=False,image_layout='hwc'))
    frozen = FrozenVLAClient(probe['vla_host'],probe['vla_port'])
    policy = R1LiteNoisePolicy(frozen.infer, settings['learner'], 'cuda:0')
    policy.actor.load_state_dict(source['components']['actor'])
    timings = []
    prefix = np.empty((0,14),np.float32)
    def infer(phase):
        nonlocal prefix
        started = time.perf_counter()
        features, token = frozen.prepare(obs,prefix=prefix)
        prepared = time.perf_counter()
        actions, _, _ = policy.select_chunk(dict(dsrl_context_id=token),features,warmup=False)
        ended = time.perf_counter()
        prefix = actions[3:8].copy()
        row = dict(phase=phase,started_at=started,finished_at=ended,prepare_ms=(prepared-started)*1000,
                   decode_actor_ms=(ended-prepared)*1000,total_ms=(ended-started)*1000)
        timings.append(row)
        print(json.dumps(row),flush=True)
    # Both shapes and actor kernels warm before measuring concurrency.
    infer('warmup_prefix0');infer('warmup_prefix5')
    for _ in range(cfg['inference_samples']):infer('idle')
    transitions = [NoiseTransition(t.obs,t.action,t.next_obs,[index+1],t.done,t.truncated,False)
                   for index,t in enumerate(source['replay'][:2])]
    if len(transitions)!=2:
        raise ValueError('Two existing replay samples are required for the bounded smoke')
    directory = output / 'fixture'
    directory.mkdir(exist_ok=True)
    torch.save(transitions,directory/'transitions.pt')
    np.savez(directory/'rewards.npz',reward=[t.reward for t in source['replay'][:2]])
    worker = LearnerProcess(settings,'cuda:0',resume)
    events = []
    try:
        with RewardClient(settings['reward_address'],timeout=settings['reward_timeout_s'],
                          context_frames=settings['reward_context_frames']) as reward, \
                ThreadPoolExecutor(max_workers=1) as pool:
            frames = [images['cam_high']['data'][...,::-1].copy()] * 17
            pending = pool.submit(reward.predict,frames,[0,8,16],probe['task'],'async-engineering')
            worker.commands.put(dict(directory=str(directory),episode_id='async-engineering',
                recording_index=-1,environment_steps=source['environment_steps'],wandb_run_id=None))
            events.append(worker.receive(timeout=60))  # First update done; second may now overlap.
            for _ in range(cfg['inference_samples']):infer('concurrent')
            pending.result(timeout=60)
            while events[-1]['kind']!='complete':events.append(worker.receive(timeout=60))
    finally:
        worker.close()
        frozen.client._ws.close()
    assert events[-1]['actor_updates']==source['updates']+2
    limit=settings['rtc_deadline_s']*1000
    overlaps = [row for row in timings if row['phase']=='concurrent' and any(
        event['kind']=='metrics' and row['started_at']<event['finished_at']
        and row['finished_at']>event['started_at'] for event in events)]
    report=dict(robot_connected=False,scope='two engineering updates; not online training credit',
                source_checkpoint=cfg['checkpoint'],events=events,timings=timings,
                inference_overlapping_gradient_updates=len(overlaps),
                rtc_deadline_ms=limit,
                concurrent_within_deadline=all(x['total_ms']<limit for x in timings if x['phase']=='concurrent'))
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(output/'report.json',flush=True)
    if not overlaps or not report['concurrent_within_deadline']:
        raise RuntimeError('Concurrent inference exceeded the configured RTC deadline')


if __name__=='__main__':
    main()
