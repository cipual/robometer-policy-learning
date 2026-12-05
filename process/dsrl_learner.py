"""Independent noise learner with atomic actor publication and saved episode jobs.

The rollout process owns robot facts and RNG. Only saved, scored, cost/reward-labeled
episode directories enter this worker; no images or robot commands cross IPC.
"""

import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import queue
import random
import time
import traceback

import numpy as np
import torch
from tqdm import tqdm


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    torch.save(value, temporary)
    temporary.replace(path)


def publish_actor(agent, output, version):
    snapshot = dict(actor={key: value.detach().cpu().clone()
                           for key, value in agent.actor.state_dict().items()},
                    updates=agent.actor_updates, critic_updates=agent.algorithm._n_updates,
                    replay_chunks=agent.admitted_h8_count,
                    policy_version=version)
    atomic_save(snapshot, output / 'actor-latest.pt')


def run_learner(settings, device, checkpoint, commands, events):
    from process.r1lite_dsrl import R1LiteDSRL
    try:
        torch.set_num_threads(settings.get('torch_num_threads', 2))
        torch.manual_seed(settings.get('seed', 42))
        np.random.seed(settings.get('seed', 42))
        random.seed(settings.get('seed', 42))
        agent = R1LiteDSRL(None, None, settings['learner'], device)
        output = Path(settings['output'])
        counters = agent.load_checkpoint(checkpoint) if checkpoint else dict(episodes=0, metadata={})
        metadata = dict(counters.get('metadata', {}))
        config_sha = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        if checkpoint and metadata['config_sha256'] != config_sha:
            raise ValueError('Learner resume configuration changed')
        warmup_updates = settings['execution'].get('learner_warmup_updates', 0)
        if warmup_updates and checkpoint and agent.buffer.size() >= agent.algorithm.batch_size:
            for _ in range(warmup_updates):
                agent.train_after_episode(max(agent.buffer.size(), agent.algorithm.learning_starts))
            # Compile/allocator warmup never changes the resumed training state.
            agent.load_checkpoint(checkpoint)
        completed = counters['episodes']
        version = metadata.get('policy_version', 0)
        learned = list(metadata.get('learned_episode_ids', []))
        budget = None
        replay_updates = metadata.get('replay_critic_updates', 0)
        if settings['learner'].get('cost_event'):
            from process.update_budget import UpdateBudget
            budget = (UpdateBudget.restore(metadata['update_budget'],
                          utd=settings['updates_per_transition'], step=agent.algorithm._n_updates,
                          replay_updates=replay_updates)
                      if checkpoint else UpdateBudget(settings['updates_per_transition']))
        if checkpoint is None:
            checkpoint = output / 'ckpt' / 'learner-initial.pt'
            metadata.update(config_sha256=config_sha, learned_episode_ids=[], policy_version=version,
                            wandb_run_id=None)
            if budget is not None:
                metadata['update_budget'] = budget.state_dict()
            agent.save_checkpoint(checkpoint, environment_steps=0, episodes=0, metadata=metadata)
        publish_actor(agent, output, version)
        events.put(dict(kind='ready', completed=completed, metadata=metadata,
                        checkpoint=str(checkpoint), replay_chunks=agent.admitted_h8_count,
                        critic_updates=agent.algorithm._n_updates,
                        actor_updates=agent.actor_updates,
                        warmup_discarded_updates=warmup_updates if checkpoint else 0))
        for job in iter(commands.get, None):
            directory = Path(job['directory'])
            episode_id = job['episode_id']
            if episode_id in learned:
                raise ValueError('An accepted episode cannot train twice')
            transitions_path = Path(job.get('transitions_file') or (directory / 'transitions.pt'))
            transitions = torch.load(transitions_path, map_location='cpu', weights_only=False)
            with np.load(directory / 'rewards.npz', allow_pickle=False) as data:
                rewards = data['reward'].copy()
            if len(rewards) != len(transitions) or not np.isfinite(rewards).all():
                raise ValueError('Reward and transition alignment changed')
            for index, (transition, reward) in enumerate(zip(transitions, rewards)):
                if transition.cost_info and transition.cost_info.get('hil_excluded'):
                    continue
                agent.add_transition(transition, float(reward), episode_id=episode_id, step_in_episode=index)
            updates = len(transitions) * settings['updates_per_transition']
            if budget is not None:
                admitted = sum(bool(t.cost_info['cost_full_h8'] and
                    not t.cost_info.get('hil_excluded') and
                    (np.isfinite(t.cost_info['cost_mc']) or t.cost_info['cost_td_valid']))
                    for t in transitions)
                budget.ingest(admitted)
                updates = min(int(budget.credits), max(0, settings['critic_steps'] - agent.algorithm._n_updates))
                if agent.admitted_h8_count < agent.algorithm.batch_size:
                    updates = 0  # Warmup retains all earned credit for later episodes.
            for _ in tqdm(range(updates), desc=f'SAC episode {job["recording_index"]}', mininterval=10):
                started = time.monotonic()
                metrics = agent.train_after_episode(agent.admitted_h8_count)
                if budget is not None:
                    if not metrics:
                        break  # Only an actual optimizer update consumes credit.
                    if agent.algorithm._n_updates != budget.updates + replay_updates + 1:
                        raise ValueError('One credit must purchase exactly one critic update')
                    budget.consume()
                    metrics.update(budget.metrics())
                    metrics.update(replay_critic_updates=replay_updates,
                                   total_realized_utd=agent.algorithm._n_updates / budget.transitions)
                if metrics:
                    row = dict(episode_id=episode_id, environment_steps=job['environment_steps'],
                               updates=agent.algorithm._n_updates,
                               actor_lr=agent.algorithm.actor_optimizer.param_groups[0]['lr'],
                               critic_lr=agent.algorithm.critic_optimizer.param_groups[0]['lr'],
                               **{key: float(value) for key, value in metrics.items()})
                    if not np.isfinite([v for k, v in row.items() if k != 'episode_id']).all():
                        raise ValueError('Non-finite online SAC metrics')
                    with (output / 'metrics.jsonl').open('a') as stream:
                        stream.write(json.dumps(row) + '\n')
                    if row['updates'] % settings['log_every'] == 0:
                        print(json.dumps(row), flush=True)
                        events.put(dict(kind='metrics', values=row, started_at=started,
                                        finished_at=time.monotonic()))
                    if row['updates'] % settings['execution']['actor_publish_updates'] == 0:
                        version += 1
                        publish_actor(agent, output, version)
                    if (settings['learner'].get('cost_event') and
                            row['updates'] % settings['visualization']['every_critic_steps'] == 0):
                        from process.cost_event_diagnostics import render
                        images = render(agent, output, f'step{row["updates"]:07d}',
                                        settings['visualization']['max_originals'])
                        events.put(dict(kind='cost_diagnostics',critic_step=row['updates'],images=images))
                hz = settings['execution'].get('learner_update_hz')
                if hz:
                    time.sleep(max(0, 1 / hz - (time.monotonic() - started)))
            completed += 1
            if (settings['learner'].get('cost_event') and
                    ((settings['trajectories'] is not None and completed == settings['trajectories'])
                     or agent.algorithm._n_updates >= settings['critic_steps'])):
                from process.cost_event_diagnostics import render
                images = render(agent, output, 'final', settings['visualization']['max_originals'])
                events.put(dict(kind='cost_diagnostics',critic_step=agent.algorithm._n_updates,images=images))
            learned.append(episode_id)
            version += 1
            metadata.update(config_sha256=config_sha, learned_episode_ids=learned,
                            policy_version=version, wandb_run_id=job.get('wandb_run_id'))
            if budget is not None:
                metadata['update_budget'] = budget.state_dict()
                values = dict(episode_id=episode_id, environment_steps=job['environment_steps'],
                              updates=agent.algorithm._n_updates, replay_critic_updates=replay_updates,
                              total_realized_utd=agent.algorithm._n_updates / budget.transitions
                              if budget.transitions else 0., **budget.metrics())
                with (output / 'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(values) + '\n')
                print(json.dumps(values), flush=True)
                events.put(dict(kind='metrics', values=values, started_at=time.monotonic(),
                                finished_at=time.monotonic()))
            rollout_path = output / 'rollout-state.pt'
            rollout = torch.load(rollout_path, map_location='cpu', weights_only=False)
            target = output / 'ckpt' / f'episode-{completed:04d}.pt'
            # The learner retains its own optimizer/RNG. Rollout RNG is a
            # separate checkpoint field and may advance while this job trains.
            agent.save_checkpoint(target, environment_steps=rollout['environment_steps'],
                                  episodes=completed, metadata=metadata)
            state = torch.load(target, map_location='cpu', weights_only=False)
            state['rollout_state'] = rollout
            atomic_save(state, target)
            publish_actor(agent, output, version)
            events.put(dict(kind='complete', episode_id=episode_id, completed=completed,
                            version=version, checkpoint=str(target),
                            critic_updates=agent.algorithm._n_updates,
                        replay_chunks=agent.admitted_h8_count, actor_updates=agent.actor_updates))
        agent.__exit__(None, None, None)
    except BaseException:
        events.put(dict(kind='error', error=traceback.format_exc()))
        raise


class LearnerProcess:
    def __init__(self, settings, device, checkpoint=None):
        context = mp.get_context('spawn')  # CUDA must never inherit a forked runtime.
        self.commands, self.events = context.Queue(), context.Queue()
        self.process = context.Process(target=run_learner,
            args=(settings, device, checkpoint, self.commands, self.events), name='dsrl-learner')
        self.process.start()
        self.initial = self.receive(timeout=120)
        if self.initial['kind'] != 'ready':
            raise RuntimeError(f'Unexpected learner startup: {self.initial}')

    def receive(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                event = self.events.get(timeout=1)
            except queue.Empty:
                if not self.process.is_alive():
                    raise RuntimeError(f'DSRL learner exited with code {self.process.exitcode}')
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError('DSRL learner did not respond')
                continue
            if event['kind'] == 'error':
                raise RuntimeError(event['error'])
            return event

    def close(self):
        self.commands.put(None)
        self.process.join(timeout=30)
        if self.process.is_alive():
            raise RuntimeError('Learner did not stop after draining accepted jobs')
        if self.process.exitcode:
            raise RuntimeError(f'Learner failed with exit code {self.process.exitcode}')
        self.commands.close()
        self.events.close()
