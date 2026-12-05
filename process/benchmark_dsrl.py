"""Measure two production-shape SAC or Cost-event updates on synthetic replay.

Input: --config with the learner configuration, device, seed and debug output.
Output: finite losses, exact resume comparison, timings, peak memory and checkpoint
size. No robot, reward service or online trajectory is created.
"""

import argparse
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import threading
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    cfg = json.loads(parser.parse_args().config.read_text())
    device = cfg.get('device', 'cuda:0')
    cuda = device.startswith('cuda')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(cfg['physical_gpu']) if cuda else ''
    import torch
    from process.r1lite_dsrl import R1LiteDSRL, NoiseTransition

    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(cfg['torch_num_threads'])
    config = cfg['learner']
    def unused(*args, **kwargs):
        raise AssertionError('The benchmark must not call a robot or a frozen service')
    observations = {key: np.zeros(size, np.float32) for key, size in config['features'].items()}
    output = Path(cfg['output'])
    output.mkdir(parents=True, exist_ok=True)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    def synchronize():
        if cuda:
            torch.cuda.synchronize()
    gpu_samples = []
    stop = threading.Event()
    def monitor():
        while not stop.is_set():
            gpu_samples.append(subprocess.check_output([
                'nvidia-smi', f'--id={cfg["physical_gpu"]}',
                '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip())
            stop.wait(.2)
    observer = threading.Thread(target=monitor, daemon=True)
    if cuda:
        observer.start()
    with R1LiteDSRL(unused, None, config, device) as agent:
        initial_heads = {name: {key: value.detach().clone() for key, value in
                          getattr(agent.actor, name)[-1].state_dict().items()}
                         for name in ('mean_processor', 'log_std_processor')}
        for index in range(config['sac']['batch_size']):
            noise = np.zeros((config['model_horizon'], config['noise_dim']), np.float32)
            info = None
            autonomous = index >= config['sac']['batch_size'] // 2
            if config.get('cost_event'):
                info = dict(
                    cost_mc=.2, cost_reward=.1, cost_done=True, cost_td_valid=True,
                    cost_full_h8=True, cost_next_noise=noise.copy(), cost_autonomous_success=autonomous,
                    noise_reference=noise.copy(), human_intervention=not autonomous,
                    noise_inversion=dict(accepted=True))
            transition = NoiseTransition(copy.deepcopy(observations), noise, copy.deepcopy(observations),
                                         list(range(1, 9)), False, False, autonomous, info)
            agent.add_transition(transition, -.5, episode_id=f'engineering-fixture-{autonomous}',
                                 step_in_episode=index)
        metrics, times = [], []
        for iteration in range(2):
            synchronize()
            start = time.perf_counter()
            values = {key: float(value) for key, value in agent.train_after_episode(
                config['sac']['learning_starts']).items()}
            synchronize()
            times.append(time.perf_counter() - start)
            if not values or not np.isfinite(list(values.values())).all():
                raise ValueError('The production-shape SAC update is not finite')
            metrics.append(values)
            if iteration == 0:
                start = time.perf_counter()
                agent.save_checkpoint(output / 'ckpt/engineering-resume.pt', environment_steps=0, episodes=0,
                                      metadata={'scope': 'synthetic benchmark only; not an online initialization'})
                save_seconds = time.perf_counter() - start
        expected = {name: {key: value.detach().clone() for key, value in
                           getattr(agent.algorithm, name).state_dict().items()}
                    for name in ('actor', 'critic', 'critic_target')}
        head_changes = {name: any(not torch.equal(value, initial_heads[name][key])
                                 for key, value in getattr(agent.actor, name)[-1].state_dict().items())
                        for name in initial_heads}
        if agent.actor_updates and not all(head_changes.values()):
            raise ValueError(f'Actor steps advanced without updating policy heads: {head_changes}')
        with R1LiteDSRL(unused, None, config, device) as restored:
            counters = restored.load_checkpoint(output / 'ckpt/engineering-resume.pt')
            repeated = {key: float(value) for key, value in restored.train_after_episode(
                config['sac']['learning_starts']).items()}
            for name, values in expected.items():
                for key, value in getattr(restored.algorithm, name).state_dict().items():
                    torch.testing.assert_close(value, values[key], rtol=0, atol=cfg['resume_atol'])
            for key, value in metrics[-1].items():
                if 'loss' in key:
                    np.testing.assert_allclose(repeated[key], value, rtol=0, atol=cfg['resume_atol'])
        report = dict(format='dsrl_production_shape_benchmark_v1', scope='synthetic replay, no robot',
                      physical_gpu=cfg['physical_gpu'] if cuda else None, device=device,
                      iterations=2, repeat_update_after_resume=True,
                      resume_counters=counters, update_seconds=times, metrics=metrics,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else None,
                      peak_reserved_bytes=torch.cuda.max_memory_reserved() if cuda else None,
                      checkpoint_bytes=(output / 'ckpt/engineering-resume.pt').stat().st_size,
                      checkpoint_save_seconds=save_seconds,
                      actor_updates=agent.actor_updates,
                      actor_heads_changed=head_changes,
                      critic_updates=agent.algorithm._n_updates,
                      parameter_counts={name: sum(p.numel() for p in getattr(agent.algorithm, name).parameters())
                                        for name in ('actor', 'critic', 'critic_target')},
                      learner_config=config,
                      gpu_samples_mib_percent=gpu_samples,
                      gpu_snapshot=subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                                            '--format=csv'], text=True) if cuda else None)
        (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(output / 'report.json', flush=True)
    stop.set()
    if cuda:
        observer.join(timeout=5)


if __name__ == '__main__':
    main()
