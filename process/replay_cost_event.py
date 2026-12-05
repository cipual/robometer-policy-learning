"""在已保存的在线噪声数据上适配 Cost-event C 与受约束的噪声 actor。

复用原生采样、目标和优化器；额外重放更新单独计数，不重复入库或赚取在线 credit。
输入：--config 指定在线配置、父 checkpoint、固定更新预算及输出；--resume 恢复本次重放。
输出：指标、原有频率的训练数据诊断、可继续 online 的完整 checkpoint；不连接机器人。
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from process.runtime_checks import load_settings, sha256


def config_identity(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def run(cfg, resume=None):
    import torch
    from tqdm import tqdm
    from process.cost_event_diagnostics import render
    from process.dsrl_learner import atomic_save
    from process.r1lite_dsrl import R1LiteDSRL
    from process.update_budget import UpdateBudget

    settings = load_settings(cfg['online_config'])
    source = json.loads(Path(cfg['source_online_config']).read_text())
    if not settings['learner'].get('noise_selection_config'):
        raise ValueError('Replay adaptation requires the explicit local noise constraint')
    output = Path(cfg['output'])
    if not resume and (output/'metrics.jsonl').exists():
        raise ValueError('Replay output already exists; use --resume')
    checkpoint = Path(resume or cfg['checkpoint'])
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state['format'] == 'dsrl_recorded_replay_dataset_v1':
        if resume or cfg.get('initialization', {}).get('kind') != 'recorded_cost_replay_from_scratch_v1':
            raise ValueError('A data-only replay artifact requires fresh model initialization')
    if not resume and cfg.get('cohort'):
        cohort = cfg['cohort']
        if sha256(cohort['checkpoint']) != cohort['sha256']:
            raise ValueError('Comparison cohort changed')
        shared = torch.load(cohort['checkpoint'], map_location='cpu', weights_only=False)
        keys = {(r.episode_id, r.step_in_episode) for r in shared['replay']}
        available = {(r.episode_id, r.step_in_episode) for r in state['replay']}
        if not keys <= available:
            raise ValueError('Comparison data does not cover all original cohort rows')
        state = dict(state, replay=[r for r in state['replay'] if
                                   (r.episode_id, r.step_in_episode) in keys],
                     demo_replay=[r for r in state['demo_replay'] if
                                  (r.episode_id, r.step_in_episode) in keys])
        state['metadata'] = copy.deepcopy(state['metadata'])
        state['metadata']['comparison_cohort'] = dict(**cohort, admitted_h8=len(keys))
    if not resume and cfg.get('hil_data'):
        if cfg.get('initialization', {}).get('kind') != 'recorded_cost_replay_from_scratch_v1':
            raise ValueError('HIL relabeling requires independent training from scratch')
        from process.hil_replay import relabel
        state, _ = relabel(state, cfg['hil_data'], sha256(checkpoint))
    metadata = copy.deepcopy(state['metadata'])
    identity = config_identity(cfg)
    if resume:
        adaptation = metadata['replay_adaptation']
        if adaptation['config_sha256'] != identity:
            raise ValueError('Replay resume configuration changed')
    else:
        if metadata['config_sha256'] != config_identity(source):
            raise ValueError('Replay parent does not match its original online configuration')
        if cfg.get('initialization', {}).get('kind') == 'recorded_cost_replay_from_scratch_v1':
            # Imported fixed data earns no online credit in this independent training.
            metadata['replay_source_training_state'] = dict(
                critic_updates=state['updates'], actor_updates=state['cost_actor_updates'],
                update_budget=metadata['update_budget'],
                replay_critic_updates=metadata.get('replay_critic_updates', 0))
            metadata['update_budget'] = UpdateBudget(settings['updates_per_transition']).state_dict()
            metadata['replay_critic_updates'] = 0
            state = dict(state, updates=0, cost_actor_updates=0, metadata=metadata)
        adaptation = dict(config_sha256=identity, parent=str(checkpoint), parent_sha256=sha256(checkpoint),
                          source_config_sha256=metadata['config_sha256'],
                          completed_updates=0, base_replay_updates=metadata.get('replay_critic_updates', 0),
                          initial_critic_updates=state['updates'],
                          initial_actor_updates=state['cost_actor_updates'], wandb_run_id=None)
    initial = adaptation['initial_critic_updates']
    completed = adaptation['completed_updates']
    replay_updates = metadata.get('replay_critic_updates', 0)
    budget = UpdateBudget.restore(metadata['update_budget'], utd=settings['updates_per_transition'],
                                  step=state['updates'], replay_updates=replay_updates)
    if state['updates'] != initial + completed:
        raise ValueError('Replay optimizer steps differ from the saved adaptation count')
    if not 0 <= completed <= cfg['updates']:
        raise ValueError('Replay update budget is outside the configured range')
    if initial + cfg['updates'] > settings['critic_steps']:
        raise ValueError('Replay exceeds the configured total critic step ceiling')
    rollout = torch.load(cfg['rollout_checkpoint'], map_location='cpu', weights_only=False)
    rollout['config_sha256'] = config_identity(settings)
    metadata.update(config_sha256=config_identity(settings), wandb_run_id=None)
    torch.set_num_threads(settings['torch_num_threads'])
    output.mkdir(parents=True, exist_ok=True)
    tracking = None
    if cfg['wandb_mode'] != 'disabled':
        import wandb
        tracking = wandb.init(project=settings['wandb_project'], group=settings['run_group'],
                              name=cfg['run_name'], mode=cfg['wandb_mode'],
                              id=adaptation['wandb_run_id'],
                              resume='must' if adaptation['wandb_run_id'] else None,
                              dir=str(output), config=cfg)
        adaptation['wandb_run_id'] = tracking.id

    started = time.monotonic()
    with R1LiteDSRL(None, None, settings['learner'], cfg['device']) as agent:
        if not resume and cfg.get('initialization') is not None:
            from process.cost_event_initialization import initialize_replay
            derived, proof = initialize_replay(state, agent, cfg['initialization'])
            adaptation['initial_actor_updates'] = derived['cost_actor_updates']
            metadata['model_initialization'] = proof
            metadata['replay_adaptation'] = adaptation
            derived['metadata'] = metadata
            checkpoint = output/'ckpt/initial.pt'
            atomic_save(derived, checkpoint)
            (output/'initialization.json').write_text(json.dumps(proof, indent=2)+'\n')
            del derived
        agent.load_checkpoint(checkpoint)
        if agent.admitted_h8_count < agent.algorithm.batch_size:
            raise ValueError('Not enough admitted full H8 rows for replay adaptation')

        def save(name):
            metadata['replay_critic_updates'] = adaptation['base_replay_updates'] + completed
            adaptation['completed_updates'] = completed
            metadata['replay_adaptation'] = adaptation
            path = output/'ckpt'/name
            agent.save_checkpoint(path, environment_steps=rollout['environment_steps'],
                                  episodes=state['episodes'], metadata=metadata,
                                  rollout_state=rollout)
            return path

        def visualize(tag):
            images = render(agent, output, tag, settings['visualization']['max_originals'])
            if tracking:
                import wandb
                tracking.log({f'cost_diagnostics/{key}': wandb.Image(path)
                              for key, path in images.items()}, step=agent.algorithm._n_updates)

        try:
            for _ in tqdm(range(completed, cfg['updates']), desc='Cost-event recorded replay', mininterval=10):
                step_started = time.monotonic()
                metrics = agent.train_after_episode(agent.admitted_h8_count)
                if not metrics or agent.algorithm._n_updates != initial + completed + 1:
                    raise ValueError('Replay must perform exactly one critic update per iteration')
                completed += 1
                row = dict(updates=agent.algorithm._n_updates, replay_updates=completed,
                           replay_critic_updates=adaptation['base_replay_updates'] + completed,
                           actor_lr=agent.algorithm.actor_optimizer.param_groups[0]['lr'],
                           critic_lr=agent.algorithm.critic_optimizer.param_groups[0]['lr'],
                           update_seconds=time.monotonic()-step_started,
                           total_realized_utd=(agent.algorithm._n_updates/budget.transitions
                                               if budget.transitions else 0.),
                           recorded_h8_updates_ratio=agent.algorithm._n_updates/agent.admitted_h8_count,
                           **budget.metrics(), **{key: float(value) for key, value in metrics.items()})
                if not np.isfinite(list(row.values())).all():
                    raise ValueError('Nonfinite replay metrics')
                with (output/'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
                if tracking:
                    tracking.log(row, step=row['updates'])
                if completed % settings['log_every'] == 0 or completed == cfg['updates']:
                    print(json.dumps(row), flush=True)
                if row['updates'] % settings['visualization']['every_critic_steps'] == 0:
                    visualize(f'step{row["updates"]:07d}')
                if row['updates'] % cfg['checkpoint_every'] == 0:
                    save(f'step{row["updates"]:07d}.pt')
            visualize('final')
            final = save('final.pt')
            summary = dict(completed_updates=completed, critic_updates=agent.algorithm._n_updates,
                           actor_updates=agent.actor_updates, checkpoint=str(final),
                           checkpoint_sha256=sha256(final), elapsed_seconds=time.monotonic()-started,
                           online_credit_ledger=budget.state_dict(),
                           total_replay_critic_updates=metadata['replay_critic_updates'],
                           replay_transitions=agent.buffer.size(),
                           success_replay_transitions=(agent.autonomous_success_buffer.size()
                                                      if agent.autonomous_success_buffer is not None else 0),
                           demo_replay_transitions=agent.demo_buffer.size() if agent.demo_buffer is not None else 0,
                           peak_memory_allocated_bytes=torch.cuda.max_memory_allocated(agent.device)
                           if agent.device.type == 'cuda' else 0,
                           rollout_environment_steps=rollout['environment_steps'],
                           robot_actions_published=0, wandb_url=tracking.url if tracking else None)
            (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
            print(json.dumps(summary), flush=True)
            return summary
        except BaseException:
            save('interrupted.pt')
            raise
        finally:
            if tracking:
                tracking.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    cfg = load_settings(args.config)
    if cfg['device'].startswith('cuda'):
        selected = str(cfg['physical_gpu'])
        if os.environ.get('CUDA_VISIBLE_DEVICES', selected) != selected:
            raise ValueError('CUDA_VISIBLE_DEVICES conflicts with configured physical_gpu')
        os.environ['CUDA_VISIBLE_DEVICES'] = selected
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    run(cfg, args.resume)


if __name__ == '__main__':
    main()
