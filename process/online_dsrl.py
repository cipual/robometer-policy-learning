"""Learn a DSRL noise policy from saved EVA execution and operator outcomes.

Use Robometer SAC or explicitly configured Cost-event C-only supervision while
retaining the native noise/RTC action mapping and independent rollout learner.

Input: --config with frozen services, learner, source clocks and output paths.
Output: source-step replay, reward/cost labels, learning metrics and checkpoints. Robot
commands are owned by the separately launched embedded EVA client.
"""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import copy
from dataclasses import dataclass, field
import hashlib
import json
import os
import random
import shutil
from pathlib import Path
import threading
import time
import traceback
from types import SimpleNamespace
import uuid

import cv2
import numpy as np


class SourceDiscontinuity(ValueError):
    """A source segment ended; actual published facts still belong to this episode."""


def materialize(observation):
    """Decode original camera pixels; the frozen VLA owns its own resize/norm."""
    images = {}
    transform = observation.get('_reference_image_transform')
    for key, packet in observation['images'].items():
        if isinstance(packet, dict):
            if transform is None or not transform['convert_bgr_to_rgb']:
                raise ValueError('Raw EVA images must declare their BGR-to-RGB conversion')
            if packet['encoding'] == 'compressed':
                bgr = cv2.imdecode(np.frombuffer(packet['data'], np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f'Invalid JPEG source: {key}')
            elif packet['encoding'] == 'array':
                bgr = np.asarray(packet['data'])
            else:
                raise ValueError('Unsupported raw source encoding')
            image = np.ascontiguousarray(bgr[..., ::-1])
        else:
            image = np.asarray(packet)
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(f'Expected uint8 RGB source: {key}')
        images[key] = image
    state = np.asarray(observation['state'], np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError('Invalid R1 Lite source state')
    return dict(state=state, images=images, prompt=observation['prompt'])


@dataclass
class Episode:
    episode_id: str
    recording_index: int
    task: str
    policy_version: int = 0
    action_control: dict | None = None
    observations: dict = field(default_factory=dict)
    decision: dict | None = None
    proposals: dict = field(default_factory=dict)
    frames: list = field(default_factory=list)
    transitions: list = field(default_factory=list)
    chunk: dict | None = None
    observation: dict | None = None
    source_time: float | None = None
    image_source_times: dict = field(default_factory=dict)
    pending: dict | None = None
    published: int = 0
    closed: bool = False
    reason: str = ''
    score: dict | None = None
    learned: bool = False
    error: str | None = None
    started_at: float = field(default_factory=time.monotonic)
    io_jobs: deque = field(default_factory=deque)
    directory: Path | None = None
    queued: bool = False
    actor_updates: int = 0
    warmup: bool = True
    segment_start: int = 0
    source_breaks: list = field(default_factory=list)
    segment_preserve_endpoint: bool = False


def _extract_bgr_images(observation):
    """Extract exact BGR uint8 camera frames for lossless post-episode HIL inversion."""
    images = {}
    transform = observation.get('_reference_image_transform')
    for key in ('cam_high', 'cam_left_wrist', 'cam_right_wrist'):
        packet = observation['images'][key]
        if isinstance(packet, dict):
            if transform is None or not transform['convert_bgr_to_rgb']:
                raise ValueError('Raw EVA images must declare their BGR-to-RGB conversion')
            if packet['encoding'] == 'compressed':
                bgr = cv2.imdecode(np.frombuffer(packet['data'], np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f'Invalid JPEG source: {key}')
            elif packet['encoding'] == 'array':
                bgr = np.asarray(packet['data'], np.uint8)
            else:
                raise ValueError('Unsupported raw source encoding')
            image = np.ascontiguousarray(bgr)
        else:
            rgb = np.asarray(packet, np.uint8)
            image = np.ascontiguousarray(rgb[..., ::-1])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(f'Expected uint8 BGR source: {key}')
        images[key] = image
    return images


class OnlineDSRL:
    def __init__(self, settings, frozen, reward, *, device, inverter=None):
        from process.r1lite_dsrl import R1LiteNoisePolicy
        self.settings, self.frozen, self.reward, self.inverter = settings, frozen, reward, inverter
        if settings.get('hil_inversion'):
            sampling = settings['learner'].get('cost_event', {}).get('sampling') or {}
            if sampling.get('kind') != 'online_hil_demo_1to1_v1':
                raise ValueError('Online HIL inversion requires online_hil_demo_1to1_v1 sampling')
            if self.inverter is None:
                raise ValueError('Online HIL inversion requires a connected inverter client')
            role = settings['hil_inversion'].get('role', 'rl_action')
            if role not in ('rl_action', 'actor_teacher'):
                raise ValueError('Unknown HIL noise supervision role')
            if role == 'actor_teacher':
                metadata = getattr(self.inverter, 'metadata', {})
                if (metadata.get('format') != 'dsrl_actor_teacher_service_v1'
                        or not metadata.get('actor_only') or metadata.get('C_target_eligible', True)):
                    raise ValueError('Actor-only HIL requires the bounded actor-teacher service')
        self.config_sha256 = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        self.agent = R1LiteNoisePolicy(frozen.infer, settings['learner'], device)
        self.device = device
        self.backend = None
        self.learner_status = dict(replay_chunks=0, actor_updates=0)
        self.latest_checkpoint = None
        self.policy_updates = -1
        self.rollout_warmup = True
        self.output = Path(settings['output'])
        self.output.mkdir(parents=True, exist_ok=True)
        self.episodes = {}
        self.active = None
        self.environment_steps = 0
        self.completed = 0
        self.version = 0
        self.lock = threading.RLock()
        self.worker = None
        self.training_error = None
        self.validation_lock = threading.Lock()
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dsrl-recording')
        self.obs_writer = ThreadPoolExecutor(max_workers=2, thread_name_prefix='dsrl-obs')
        self.reward_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dsrl-relabel')
        self.learning_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dsrl-ingest')

    @property
    def training_pending(self):
        return any(ep.queued and not ep.learned and not ep.error for ep in self.episodes.values())

    def start(self, checkpoint=None):
        if self.backend is not None:
            return
        from process.dsrl_learner import LearnerProcess
        settings = {key: value for key, value in self.settings.items() if key != 'wandb_run'}
        self.backend = LearnerProcess(settings, self.device, checkpoint)
        initial = self.backend.initial
        self.learner_status = dict(replay_chunks=initial['replay_chunks'], actor_updates=initial['actor_updates'])
        self.latest_checkpoint = initial['checkpoint']
        self.completed = initial['completed']
        self._refresh_actor()

    def _refresh_actor(self):
        import torch
        snapshot = torch.load(self.output / 'actor-latest.pt', map_location='cpu', weights_only=False)
        self.agent.actor.load_state_dict(snapshot['actor'])
        self.agent.actor.eval()
        self.version, self.policy_updates = snapshot['policy_version'], snapshot['updates']
        self.rollout_warmup = snapshot['replay_chunks'] < self.settings['learner']['sac']['learning_starts']
        if self.settings['learner'].get('cost_event'):
            self.rollout_warmup |= (snapshot['critic_updates'] <
                self.settings['learner']['cost_event']['actor_start_critic_steps'])
            self.learner_status['critic_updates'] = snapshot['critic_updates']
        self.learner_status.update(replay_chunks=snapshot['replay_chunks'], actor_updates=snapshot['updates'])

    def _save_rollout_state(self):
        import torch
        from process.dsrl_learner import atomic_save
        state = dict(format='r1lite_dsrl_rollout_v1', config_sha256=self.config_sha256,
                     environment_steps=self.environment_steps, prior_rng=self.agent.prior_rng.get_state(),
                     torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(self.agent.device)
                         if self.agent.device.type == 'cuda' else None)
        atomic_save(state, self.output / 'rollout-state.pt')

    def _summary(self):
        limit = self.settings['trajectories']
        pending = sum(ep.queued and not ep.learned and not ep.error for ep in self.episodes.values())
        trajectory_limit_reached = limit is not None and len(self.episodes) >= limit
        critic_limit_reached = (self.settings['learner'].get('cost_event') is not None and
                                self.learner_status.get('critic_updates', 0) >= self.settings['critic_steps'])
        summary = dict(collected_trajectories=len(self.episodes), learned_trajectories=self.completed,
                       trajectory_budget=self.settings['trajectories'], environment_steps=self.environment_steps,
                       latest_checkpoint=self.latest_checkpoint, **self.learner_status,
                       pending_trajectories=pending,
                       active_episode=self.active.episode_id if self.active else None,
                       rollout_actor_updates=self.policy_updates, rollout_policy_version=self.version,
                       complete=(trajectory_limit_reached or critic_limit_reached) and
                                pending == 0 and self.active is None, error=self.training_error)
        self._write_record(self.output / 'training_summary.json', json.dumps(summary, indent=2) + '\n')
        return summary

    def _directory(self, episode):
        if episode.directory is None:
            episode.directory = self.output / 'replay' / episode.episode_id
            episode.directory.mkdir(parents=True, exist_ok=True)
        return episode.directory

    def _check_io(self, episode, *, wait=False):
        while episode.io_jobs and (wait or episode.io_jobs[0].done()):
            episode.io_jobs.popleft().result()

    @staticmethod
    def _write_record(path, content):
        temporary = path.with_suffix('.partial')
        temporary.write_text(content)
        temporary.replace(path)

    def _record(self, episode):
        record = dict(episode_id=episode.episode_id, recording_episode_index=episode.recording_index,
                      task=episode.task, published_steps=episode.published, closed=episode.closed,
                      end_reason=episode.reason, score=episode.score, learned=episode.learned,
                      error=episode.error, policy_version=episode.policy_version,
                      action_control=episode.action_control, queued=episode.queued,
                      actor_updates=episode.actor_updates, warmup=episode.warmup,
                      segment_start=episode.segment_start, source_breaks=episode.source_breaks)
        path = self._directory(episode) / 'episode.json'
        episode.io_jobs.append(self.writer.submit(self._write_record, path,
                               json.dumps(record, ensure_ascii=False, indent=2) + '\n'))

    def _episode(self, message):
        ep = self.active
        if ep is None or ep.episode_id != message['episode_id'] or ep.closed:
            raise ValueError('No matching active DSRL episode')
        return ep

    def _observe(self, ep, raw):
        self._check_io(ep)
        t = float(raw['_residual_capture_time'])
        if not np.isfinite(t) or (ep.source_time is not None and t <= ep.source_time):
            raise ValueError('DSRL source time must strictly advance')
        if ep.source_time is None and ep.source_breaks:
            previous = ep.source_breaks[-1]['last_source_time']
            if previous is not None and t <= previous:
                raise SourceDiscontinuity('Recovery requires a source newer than the interrupted segment')
        obs = materialize(raw)
        if obs['prompt'] != ep.task:
            raise ValueError('Task changed within an episode')
        # Prefix0 preparation holds the robot, including after an earlier
        # segment published actions. Its latency is not an executed edge.
        if (ep.published > ep.segment_start and ep.source_time is not None
                and t - ep.source_time > self.settings['max_source_gap_s']):
            raise SourceDiscontinuity('Discontinuous DSRL source observations')
        if ep.pending is not None:
            ep.frames.append(obs['images']['cam_high'].copy())
            pending = ep.pending
            # Raw frame compression competes with rollout/learner CPU work and
            # can leave seconds of queued writes at the factual end barrier.
            # Store the identical arrays without deflate; admission still waits
            # for every write and propagates any failure.
            ep.io_jobs.append(self.writer.submit(np.savez,
                                self._directory(ep) / f'step-{ep.published - 1:06d}.npz',
                                action=pending['action'], state=pending['state'], next_state=obs['state'],
                                source_time=pending['source_time'], next_source_time=t,
                                publication_completed_at=pending['publication_completed_at'],
                                camera_keys=np.asarray(list(raw['_image_source_times'])),
                                image_source_times=np.asarray([pending['image_source_times'][key]
                                                               for key in raw['_image_source_times']]),
                                next_image_source_times=np.asarray(list(raw['_image_source_times'].values())),
                                post_frame=obs['images']['cam_high'], chunk_id=pending['chunk_id'],
                                chunk_row=pending['row']))
            ep.pending = None
        elif ep.published == ep.segment_start:
            # Initial VLA preparation happens while holding. Replace the
            # unpublished endpoint with the fresh source of the first command.
            frame = obs['images']['cam_high'].copy()
            if not ep.frames:
                ep.frames.append(frame)
            elif not ep.segment_preserve_endpoint:
                ep.frames[ep.published] = frame
            initial = ('initial.npz' if ep.segment_start == 0
                       else f'segment-{ep.segment_start:06d}-initial.npz')
            ep.io_jobs.append(self.writer.submit(np.savez_compressed,
                                                self._directory(ep) / initial, frame=frame))
        ep.observation, ep.source_time = obs, t
        ep.image_source_times = dict(raw['_image_source_times'])
        ep.observations[ep.published] = raw
        ep.observations = {step: value for step, value in ep.observations.items() if step >= ep.published-5}

    def _close_decision(self, ep, next_features, endpoint, *, terminal=False):
        from process.r1lite_dsrl import NoiseTransition
        decision = ep.decision
        if decision is not None:
            edges = list(range(decision['source_step']+1, endpoint+1))
            # Startup 0->3 precedes the regular 3,11,19... decision clock.
            # Preserve it in raw facts; never assign an 8-step discount to it.
            if edges and (len(edges) == self.settings['learner']['chunk_size'] or terminal):
                ep.transitions.append(NoiseTransition(decision['features'], decision['noise'], next_features,
                                                      edges, False, False, False,
                                                      reference_noise=decision['reference_noise']))

    def _prefetch(self, message):
        with self.lock:
            ep = self._episode(message)
            step = int(message['source_step'])
            raw = ep.observations[step]
            if float(raw['_residual_capture_time']) != message['source_time']:
                raise ValueError('RTC generation source was not observed on this episode')
            prefix = np.asarray(message['prefix'], np.float32).reshape(-1, 14)
            segment_number = len(ep.source_breaks)
            local_step = step - ep.segment_start
            if local_step == 0:
                if len(prefix) or ep.decision is not None:
                    raise ValueError('RTC initial generation must have prefix0')
            else:
                if local_step % 8 != 3 or len(prefix) != 5:
                    raise ValueError('RTC prefetch requires the five committed commands at H8 minus5')
                np.testing.assert_array_equal(prefix, ep.chunk['actions'][3:8])
        # Slow RPC must never hold the observation/publication lock. Control
        # continues through the already committed prefix while this runs.
        features, context_id = self.frozen.prepare(raw, prefix=prefix)
        with self.lock:
            if ep.closed or self.active is not ep or len(ep.source_breaks) != segment_number:
                raise ValueError('Discarded RTC source cannot sample a new noise action')
        warmup = self.rollout_warmup
        actions, noise, proposals = self.agent.select_chunk(
            {'dsrl_context_id': context_id}, features, warmup=warmup)
        with self.lock:
            if ep.closed or self.active is not ep or len(ep.source_breaks) != segment_number:
                raise ValueError('RTC proposal completed after the episode was closed')
            self._close_decision(ep, features, step)
            token = uuid.uuid4().hex
            ep.decision = dict(source_step=step, features=features, noise=noise,
                               reference_noise=proposals['baseline_noise'].copy())
            ep.proposals[token] = dict(actions=actions, source_step=step, prefix=prefix,
                                      source_time=message['source_time'], start_step=step+len(prefix))
            ep.io_jobs.append(self.writer.submit(np.savez_compressed,
                self._directory(ep)/f'chunk-{token}.npz', actions=actions, noise=noise,
                source_step=step, execution_start_step=step+len(prefix), prefix=prefix,
                source_time=message['source_time'],
                **{f'feature_{key}': value for key, value in features.items()}, **proposals))
            if self.settings.get('hil_inversion'):
                bgr_images = _extract_bgr_images(raw)
                ep.io_jobs.append(self.obs_writer.submit(
                    np.savez, self._directory(ep)/f'chunk-obs-{token}.npz', **bgr_images))
            return dict(ok=True, proposal_id=token, source_step=step, actions=actions)

    def request(self, message):
        if message.get('kind') == 'prefetch':
            return self._prefetch(message)
        if message.get('kind') == 'validate':
            # Setup inference is discarded by EVA and owns no episode, replay,
            # actor sample or control credit. It may run while the idle learner
            # updates; it only calls the independently frozen service.
            if self.active is not None:
                raise ValueError('Cannot run setup validation during an active trajectory')
            with self.validation_lock:
                obs = materialize(message['observation'])
                features, context_id = self.frozen.prepare(message['observation'], prefix=np.empty((0,14),np.float32))
                for key, size in self.settings['learner']['features'].items():
                    if np.asarray(features[key]).shape != (size,):
                        raise ValueError(f'Unexpected frozen feature shape: {key}')
                cfg = self.settings['learner']
                import torch
                generator = torch.Generator(device='cpu').manual_seed(cfg['warmup_seed'])
                noise = torch.randn((cfg['model_horizon'], cfg['noise_dim']), generator=generator).numpy()
                from process.r1lite_dsrl import compose_qpos_actions
                result = self.frozen.infer({'dsrl_context_id': context_id}, noise=noise, baseline_noise=noise)
                actions, _ = compose_qpos_actions(result, cfg['chunk_size'],
                                                  frozen_grippers=True)
                if actions.shape != (cfg['chunk_size'], 14) or not np.isfinite(actions).all():
                    raise ValueError('Invalid frozen setup output')
                return dict(ok=True, actions=actions, action_mode='qpos', validation_only=True)
        if message.get('kind') == 'discard':
            with self.lock:
                if self.training_error:
                    raise RuntimeError(f'Learner stopped: {self.training_error}')
                index = int(message['recording_episode_index'])
                ep = self.episodes[index]
                if ep.episode_id != message['episode_id'] or ep.learned or ep.queued:
                    raise ValueError('Only this unsaved, unlearned trajectory can be discarded')
                ep.closed, ep.reason, ep.error = True, 'discarded', 'Operator B/return: no save or learning'
                if self.active is ep:
                    self.active = None
                jobs = list(ep.io_jobs)
                ep.io_jobs.clear()
                remaining = [job for job in jobs if not job.cancel()]
                directory = self._directory(ep)
                events = self.output / 'discarded'
                events.mkdir(exist_ok=True)
                self._write_record(events / f'{ep.episode_id}.json', json.dumps(dict(
                    episode_id=ep.episode_id, recording_episode_index=index,
                    published_steps=ep.published, reason=ep.error), indent=2) + '\n')
                del self.episodes[index]
                ep.frames.clear()
                ep.transitions.clear()
                self._save_rollout_state()
                self._summary()
                checkpoint = self.latest_checkpoint
            for job in remaining:
                try:
                    job.result()
                except Exception:
                    pass
            if directory.exists():
                shutil.rmtree(directory)
            return dict(ok=True, discarded=True, training_excluded=True,
                        checkpoint=checkpoint)
        with self.lock:
            if self.training_error:
                raise RuntimeError(f'Learner stopped: {self.training_error}')
            kind = message.get('kind')
            if kind == 'status':
                if self.backend is not None and not self.backend.process.is_alive():
                    raise RuntimeError('DSRL learner process is no longer alive')
                return dict(ok=True, **self._summary())
            if kind == 'begin':
                if self.active is not None:
                    raise ValueError('Finish the active DSRL episode first')
                limit = self.settings['trajectories']
                if limit is not None and len(self.episodes) >= limit:
                    raise ValueError('The approved trajectory budget is exhausted')
                index = int(message['recording_episode_index'])
                if index in self.episodes:
                    raise ValueError('Native recording episode index was already used')
                if message['task'] != self.settings['task']:
                    raise ValueError('Unexpected PackTask instruction')
                self.start()
                self._refresh_actor()  # Never swap parameters inside an active RTC trajectory.
                ep = Episode(uuid.uuid4().hex, index, message['task'], self.version,
                             dict(self.settings['action_control']))
                ep.actor_updates, ep.warmup = self.policy_updates, self.rollout_warmup
                self.episodes[index] = self.active = ep
                self._record(ep)
                return dict(ok=True, episode_id=ep.episode_id, policy_version=self.version,
                            actor_updates=self.policy_updates, warmup=self.rollout_warmup)
            if kind in ('score', 'score_check'):
                ep = self.episodes[int(message['recording_episode_index'])]
                fields = message['fields']
                score, maximum = int(fields['score']), int(fields['max_score'])
                if maximum != self.settings['outcome_max_score'] or not 0 <= score <= maximum:
                    raise ValueError('Outcome score disagrees with the configured protocol')
                target_changed = (ep.score is not None and
                                  (score, maximum) != (ep.score['score'], ep.score['max_score']))
                if target_changed and (ep.learned or ep.queued):
                    raise ValueError('Cannot silently change a label already used for training')
                if kind == 'score_check':
                    return dict(ok=True)
                ep.score = fields
                self._record(ep)
                if ep.error or not ep.transitions:
                    return dict(ok=True, training_excluded=ep.error or 'No valid executed transitions')
                self._schedule(ep)
                return dict(ok=True)
            ep = self._episode(message)
            try:
                if kind == 'censor':
                    # No task outcome, no fabricated endpoint and no transition
                    # across the outage. Keep all earlier valid eight-edge TDs.
                    ep.segment_preserve_endpoint = ep.pending is None and bool(ep.frames)
                    if ep.pending is not None:
                        pending = ep.pending
                        ep.io_jobs.append(self.writer.submit(np.savez_compressed,
                            self._directory(ep)/f'censored-step-{ep.published-1:06d}.npz',
                            **{key:value for key,value in pending.items() if key != 'image_source_times'},
                            camera_keys=np.asarray(list(pending['image_source_times'])),
                            image_source_times=np.asarray(list(pending['image_source_times'].values())),
                            reason=str(message['reason'])))
                        ep.frames.append(None)
                    ep.pending = None
                    ep.source_breaks.append(dict(published_step=ep.published,
                        last_source_time=ep.source_time, reason=str(message['reason'])))
                    ep.segment_start = ep.published
                    ep.source_time, ep.observation, ep.decision, ep.chunk = None, None, None, None
                    ep.observations.clear()
                    ep.proposals.clear()
                    ep.error = None
                    self._record(ep)
                    self._save_transitions(ep)
                    self._save_rollout_state()
                    return dict(ok=True, segment_start=ep.segment_start)
                if kind == 'abort':
                    ep.closed, ep.reason, ep.error = True, 'unknown', message['error']
                    self.active = None
                    self._record(ep)
                    self._save_rollout_state()
                    return dict(ok=True, training_excluded=True)
                if kind == 'observe':
                    self._observe(ep, message['observation'])
                    return dict(ok=True)
                if kind == 'activate':
                    proposal = ep.proposals.pop(message['proposal_id'])
                    if ep.published != proposal['start_step']:
                        raise ValueError('RTC proposal is not aligned with the executed source clock')
                    if ep.chunk is not None and ep.chunk['published'] != 8:
                        raise ValueError('Cannot replace an unacknowledged H8')
                    ep.chunk = dict(chunk_id=message['proposal_id'], actions=proposal['actions'], published=0)
                    return dict(ok=True, actions=proposal['actions'], chunk_id=message['proposal_id'])
                if kind == 'published':
                    chunk = ep.chunk
                    row = int(message['row'])
                    if chunk is None or message['chunk_id'] != chunk['chunk_id'] or row != chunk['published']:
                        raise ValueError('Publication acknowledgement does not match the proposal')
                    if ep.pending is not None or message['source_time'] != ep.source_time:
                        raise ValueError('Publication acknowledgement source is invalid')
                    action = np.asarray(message['action'], np.float32)
                    expected = chunk['actions'][row].copy()
                    for index in (6, 13):
                        expected[index] = 100 if expected[index] >= self.settings['gripper_threshold'] else 0
                    if self.settings['learner'].get('cost_event'):
                        fact = message['cost_feedback']
                        autonomous = np.asarray(fact['autonomous_action'], np.float32)
                        raw_delta = np.asarray(fact['human_delta_raw'], np.float32)
                        if raw_delta.shape != (14,) or not np.isfinite(raw_delta).all():
                            raise ValueError('Actual finite raw VR correction required for each publication')
                        np.testing.assert_allclose(autonomous, expected, rtol=0, atol=1e-6)
                        expected = autonomous + raw_delta
                        expected[[6, 13]] = np.clip(expected[[6, 13]], 0., 100.)
                        cost_path = self._directory(ep) / f'cost-command-{ep.published:06d}.npz'
                        payload = dict(human_delta_raw=raw_delta, human_active=bool(fact['human_active']),
                            autonomous_action=autonomous, executed_action=action.copy(),
                            frame_index=ep.published-ep.segment_start, capture_time=ep.source_time,
                            episode_id=ep.episode_id, clock_id=f'{ep.episode_id}:{ep.segment_start}',
                            state=ep.observation['state'])
                        ep.io_jobs.append(self.writer.submit(np.savez, cost_path, **payload))
                    np.testing.assert_allclose(action, expected, rtol=0, atol=1e-6)
                    ep.pending = dict(action=action.copy(), state=ep.observation['state'].copy(),
                                      image_source_times=dict(ep.image_source_times),
                                      source_time=ep.source_time, chunk_id=chunk['chunk_id'], row=row,
                                      publication_completed_at=float(message['publication_completed_at']))
                    chunk['published'] += 1
                    ep.published += 1
                    self.environment_steps += 1
                    self._record(ep)
                    return dict(ok=True, stop_requested=(ep.published >= self.settings['max_episode_steps']
                                or time.monotonic() - ep.started_at >= self.settings['max_episode_seconds']))
                if kind == 'end':
                    if message['observation'] is None:
                        raise ValueError('Missing final post-action observation; preserve as unknown')
                    self._observe(ep, message['observation'])
                    features = self.frozen.features(message['observation'], prefix=message.get('prefix'))
                    self._close_decision(ep, features, ep.published, terminal=True)
                    self._check_io(ep, wait=True)
                    ep.closed, ep.reason = True, message['reason']
                    self._save_transitions(ep)
                    self.active = None
                    self._record(ep)
                    self._save_rollout_state()
                    self._schedule(ep)
                    return dict(ok=True)
                raise ValueError(f'Unsupported DSRL request: {kind}')
            except SourceDiscontinuity:
                raise
            except Exception as error:
                ep.error = str(error)
                if kind == 'end':
                    ep.closed, ep.reason = True, 'unknown'
                    self.active = None
                self._record(ep)
                raise

    def _schedule(self, ep):
        if not ep.closed or ep.score is None or ep.learned or ep.queued:
            return
        if ep.error or not ep.transitions:
            raise ValueError('An invalid or empty source trajectory cannot train the learner')
        success = ep.score['score'] == ep.score['max_score']
        truncated = ep.reason == 'time_limit' and not success
        # A partial time-limit chunk has a shorter discount than SAC's fixed K.
        # Preserve its raw facts, but exclude that incomplete transition from SAC.
        if truncated and len(ep.transitions[-1].frame_indices) != self.settings['learner']['chunk_size']:
            ep.transitions.pop()
        if not ep.transitions:
            raise ValueError('No complete transitions before the time limit')
        last = ep.transitions[-1]
        # A human outcome after an outage must not turn an earlier complete
        # chunk into a fabricated terminal endpoint or receive a success bonus.
        terminal_observed = last.frame_indices[-1] == ep.published
        last.done = not truncated and terminal_observed
        last.truncated = truncated or not terminal_observed
        last.success = success and terminal_observed
        frames = ep.frames[:last.frame_indices[-1] + 1]
        ep.queued = True
        labels = self.reward_worker.submit(self._reward_episode, ep, frames)
        self.worker = self.learning_worker.submit(self._learn, ep, labels)
        self._summary()

    def _save_transitions(self, ep):
        import torch
        path = self._directory(ep) / 'transitions.pt'
        temporary = path.with_suffix('.partial')
        torch.save(ep.transitions, temporary)
        temporary.replace(path)

    def _wait_recording(self, ep):
        deadline = time.monotonic() + self.settings['save_timeout_s']
        manifest = Path(self.settings['recording_manifest'])
        while time.monotonic() < deadline:
            try:
                rows = [json.loads(line) for line in manifest.read_text().splitlines()]
            except (FileNotFoundError, json.JSONDecodeError):
                rows = []
            row = next((row for row in rows if row.get('episode_index') == ep.recording_index), None)
            if row is not None:
                if row.get('policy_episode_id') != ep.episode_id:
                    raise ValueError('Native recording and learner episode identity disagree')
                if row.get('save_status') == 'failed':
                    raise RuntimeError('Native trajectory saving failed; no training credit')
                # Native RL appends its row only after parquet/videos finish;
                # unlike EVAL, it does not write queued/saved placeholder rows.
                if int(row.get('length', 0)) > 0:
                    if any(row.get(key) != ep.score.get(key) for key in ('score', 'max_score')):
                        raise ValueError('Native recording and learner outcome disagree')
                    return
            time.sleep(0.1)
        raise TimeoutError('Native recording did not finish before reward/learning')

    def _reward_episode(self, ep, frames):
        # B/return remains a true discard: only a scored, saved recording may
        # enter the reward queue. Reward inference overlaps subsequent rollout
        # and the learner's updates on earlier accepted trajectories.
        self._wait_recording(ep)
        self._check_io(ep, wait=True)
        self._save_transitions(ep)
        if self.settings['learner'].get('cost_event'):
            return self._cost_episode(ep)
        from process.r1lite_dsrl import score_transitions
        progress, success = score_transitions(self.reward, self.settings['learner'], frames,
                                             ep.transitions, ep.task, ep.episode_id)
        rewards = progress - self.settings['learner']['step_penalty'] + np.asarray(
            [item.success for item in ep.transitions]) * self.settings['learner']['success_bonus']
        np.savez_compressed(self._directory(ep) / 'rewards.npz', progress=progress,
                            success_prediction=success, reward=rewards,
                            endpoint_indices=[item.frame_indices[-1] for item in ep.transitions])
        outcome = dict(episode_id=ep.episode_id, recording_episode_index=ep.recording_index,
                       published_steps=ep.published, rewarded_chunks=len(ep.transitions),
                       progress_mean=float(progress.mean()), success_prediction_mean=float(success.mean()),
                       reward_mean=float(rewards.mean()), operator_success=bool(ep.transitions[-1].success))
        print(json.dumps(outcome), flush=True)
        if self.settings.get('wandb_run'):
            self.settings['wandb_run'].log({f'episode/{key}': value for key, value in outcome.items()
                                             if key != 'episode_id'})
        ep.frames.clear()
        return outcome

    def _cost_episode(self, ep):
        from process.cost_event import load_reference, request_cost, command_returns, transition_targets
        from tqdm import tqdm
        source, calibration, maximum = load_reference(self.settings['cost_reference'])
        raw, clocks, steps, human_active = [], [], [], []
        paths = sorted(self._directory(ep).glob('cost-command-*.npz'))
        if len(paths) != ep.published:
            raise ValueError('Missing real cost facts; never replace missing VR costs with zero')
        for index, path in enumerate(tqdm(paths,desc=f'Cost source {ep.recording_index}',mininterval=10)):
            if path.name != f'cost-command-{index:06d}.npz':
                raise ValueError('Cost command stream has a missing published step')
            with np.load(path, allow_pickle=False) as fact:
                raw.append(fact['human_delta_raw'].copy())
                human_active.append(bool(fact['human_active']))
                clocks.append(fact['clock_id'].item()); steps.append(int(fact['frame_index']))
        costs = request_cost(raw, calibration, maximum)
        outcome = 'success' if ep.score['score'] == ep.score['max_score'] else 'failure'
        stream = command_returns(costs, clocks, steps, quiet_steps=source['cost_event_boundary']['quiet_steps'],
                                 outcome=outcome)
        labels = transition_targets(ep.transitions, stream, outcome=outcome)
        autonomous_success = outcome == 'success' and not any(human_active) and not np.any(np.asarray(raw))
        for transition, label in zip(ep.transitions, labels):
            label['cost_autonomous_success'] = bool(autonomous_success)
            if self.settings['learner'].get('noise_selection_config'):
                if transition.reference_noise is None:
                    raise ValueError('Constrained noise learning requires its actual Gaussian reference')
                label['noise_reference'] = transition.reference_noise.copy()
            transition.cost_info = label
        self._save_transitions(ep)
        np.savez_compressed(self._directory(ep)/'cost-labels.npz', **stream, fixed_maximum=maximum)
        # The native learner keeps an inert reward field for its replay schema;
        # only the explicitly recorded cost targets enter CostEventSAC.
        np.savez_compressed(self._directory(ep)/'rewards.npz', reward=np.zeros(len(ep.transitions),np.float32))
        hil_stats, transitions_file = {}, None
        if self.settings.get('hil_inversion'):
            hil_stats, transitions_file = self._hil_relabel_episode(ep)
        summary=dict(recording_episode_index=ep.recording_index,fixed_maximum=maximum,
            event_ends=int(stream['event_end'].sum()),dense_cost=float(np.nansum(costs)),
            human_active_fraction=float(np.mean(human_active)),published_steps=ep.published,
            full_h8=sum(label['cost_full_h8'] for label in labels),operator_success=outcome=='success',
            autonomous_success=bool(autonomous_success),human_active_steps=int(np.count_nonzero(human_active)),
            **hil_stats)
        (self._directory(ep)/'cost-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary),flush=True)
        if self.settings.get('wandb_run'):
            self.settings['wandb_run'].log({'episode/'+key:value for key,value in summary.items()})
        ep.frames.clear()
        if transitions_file is not None:
            return dict(summary=summary, transitions_file=str(transitions_file))
        return summary

    def _hil_relabel_episode(self, ep):
        """Prepare facts and apply either inverse RL actions or actor-only noise targets."""
        import torch
        from process.prepare_hil_noise import RTC_FORMAT, queue_view
        from process.runtime_checks import sha256

        started = time.monotonic()
        ep_dir = self._directory(ep)
        hil_cfg = self.settings['hil_inversion']
        actor_only = hil_cfg.get('role', 'rl_action') == 'actor_teacher'
        norm = json.loads(Path(hil_cfg['norm_stats']).read_text())['norm_stats']['actions']
        noise_bound = float(self.settings['learner']['noise_bound'])
        chunks = {}
        for path in ep_dir.glob('chunk-*.npz'):
            if path.name.startswith('chunk-obs-'):
                continue
            token = path.stem[len('chunk-'):]
            with np.load(path, allow_pickle=False) as data:
                chunks[int(data['source_step'])] = (path, token)
        facts_cache = {}
        def read_fact(step):
            if step not in facts_cache:
                with np.load(ep_dir / f'cost-command-{step:06d}.npz', allow_pickle=False) as fact:
                    facts_cache[step] = {k: fact[k].copy() for k in fact.files}
            return facts_cache[step]

        relabeled = copy.deepcopy(ep.transitions)
        sources_dir = ep_dir / 'hil-inversion' / 'sources'
        cases, case_indices = [], {}
        missing_actor_sources = 0
        for index, transition in enumerate(relabeled):
            info = transition.cost_info
            legal = bool(info and info['cost_full_h8']
                         and (np.isfinite(info['cost_mc']) or info['cost_td_valid']))
            if not legal:
                if info is not None:
                    info['human_intervention'] = False
                    info['hil_excluded'] = True
                continue
            start = int(transition.frame_indices[0]) - 1
            chunk_path, token = chunks[start]
            with np.load(chunk_path, allow_pickle=False) as data:
                chunk = {k: data[k].copy() for k in data.files}
            row_view = SimpleNamespace(obs=transition.observation, next_obs=transition.next_observation,
                                       action=transition.noise)
            view = queue_view(row_view, transition, chunk, read_fact, ep.published, norm)
            info['human_intervention'] = bool(view['human_intervention'])
            if actor_only:
                info.update(rl_action_kind='recorded_behavior_with_human_assistance', hil_excluded=False)
            else:
                transition.observation = dict(transition.observation, rtc_prefix=view['current_rtc'])
                transition.next_observation = dict(transition.next_observation, rtc_prefix=view['next_rtc'])
                info['rtc_reconstruction'] = dict(
                    kind=RTC_FORMAT, episode_id=ep.episode_id, step_in_episode=index,
                    human_intervention=bool(view['human_intervention']),
                    observed_body_steps=int(view['observed_body_steps']),
                    reconstructed_next_prefix_steps=int(view['reconstructed_next_prefix_steps']),
                )
            if not view['human_intervention']:
                info['hil_excluded'] = False
                continue
            obs_path = ep_dir / f'chunk-obs-{token}.npz'
            if not obs_path.exists():
                if actor_only:
                    info['actor_teacher'] = dict(kind='bounded_actor_imitation_target_v1', accepted=False,
                                                C_target_eligible=False, reason='missing_lossless_source')
                    missing_actor_sources += 1
                    continue
                raise ValueError(f'Missing lossless online observation frames for HIL inversion: {obs_path}')
            with np.load(obs_path, allow_pickle=False) as obs_data:
                images = {k: obs_data[k].copy() for k in ('cam_high', 'cam_left_wrist', 'cam_right_wrist')}
            sources_dir.mkdir(parents=True, exist_ok=True)
            case_id = f'{ep.episode_id}-{index:06d}'
            src_path = sources_dir / f'{case_id}.npz'
            np.savez_compressed(
                src_path,
                state=chunk['feature_state'],
                prefix=view['original_prefix'] if actor_only else view['prefix'],
                original_prefix=view['original_prefix'],
                executed_mask=view['executed_mask'],
                reference=chunk['baseline_noise'],
                recorded_selected=chunk['noise'] * noise_bound,
                recorded_actions=chunk['dsrl_actions'],
                executed_actions=view['executed_actions'],
                **images,
            )
            cases.append(dict(case_id=case_id, episode_id=ep.episode_id, step_in_episode=index,
                              file=str(src_path), sha256=sha256(src_path)))
            if actor_only:
                human = np.zeros(8, bool)
                for i in np.flatnonzero(view['executed_mask']):
                    fact = read_fact(start+len(view['original_prefix'])+int(i))
                    human[i] = bool(fact['human_active']) or bool(np.any(fact['human_delta_raw']))
                feature_file = ep_dir/'actor-teacher/features'/f'{case_id}.npz'
                feature_file.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(feature_file, human_mask=human, **transition.observation)
                cases[-1].update(features=str(feature_file), features_sha256=sha256(feature_file))
            case_indices[case_id] = index

        if actor_only:
            from process.actor_teacher_replay import attach_actor_teachers
            from process.dsrl_learner import atomic_save
            results = self.inverter.invert_episode(cases, ep_dir/'actor-teacher') if cases else []
            annotated = attach_actor_teachers(relabeled, cases, results)
            out_path = ep_dir/'transitions-actor-teacher.pt'
            atomic_save(annotated, out_path)
            stats = dict(hil_actor_only=1, hil_windows=len(cases)+missing_actor_sources,
                         actor_teacher_accepted=sum(bool(x['accepted']) for x in results),
                         actor_teacher_rejected=sum(not x['accepted'] for x in results),
                         actor_teacher_missing_sources=missing_actor_sources,
                         actor_teacher_source_fit_failed=sum(not x['source_fit_passed'] for x in results),
                         actor_teacher_seconds=float(time.monotonic()-started))
            from process.invert_hil_noise import write_json
            (ep_dir/'actor-teacher').mkdir(parents=True, exist_ok=True)
            write_json(ep_dir/'actor-teacher/summary.json', stats)
            return stats, out_path

        accepted_count = rejected_count = src_fail = tgt_fail = 0
        if cases:
            labels_dir = ep_dir / 'hil-inversion' / 'labels'
            results = self.inverter.invert_episode(cases, labels_dir)
            if len(results) != len(cases):
                raise ValueError('HIL inverter returned a mismatched number of window results')
            for case, result in zip(cases, results, strict=True):
                if result['case_id'] != case['case_id'] or result['source_sha256'] != case['sha256']:
                    raise ValueError('HIL inversion result identity disagrees with source window')
                transition = relabeled[case_indices[case['case_id']]]
                info = transition.cost_info
                info['noise_inversion'] = {
                    key: result[key] for key in (
                        'accepted', 'source_fit', 'target_fit',
                        'noise_delta_rms', 'noise_delta_max', 'noise_projected',
                    )
                }
                accepted = bool(
                    result['accepted']
                    and result['source_fit']['accepted']
                    and result['target_fit']['accepted']
                    and not result['noise_projected']
                )
                if accepted:
                    if sha256(result['file']) != result['sha256']:
                        raise ValueError('Accepted teacher noise file SHA256 mismatch')
                    with np.load(result['file'], allow_pickle=False) as data:
                        action = (data['noise'].copy() / noise_bound).astype(np.float32)
                    if action.shape != transition.noise.shape or not np.isfinite(action).all():
                        raise ValueError('Finite full-horizon teacher noise required')
                    transition.noise = action
                    info['hil_excluded'] = False
                    accepted_count += 1
                else:
                    info['hil_excluded'] = True
                    rejected_count += 1
                    if not result['source_fit']['accepted']:
                        src_fail += 1
                    if not result['target_fit']['accepted']:
                        tgt_fail += 1

        out_path = ep_dir / 'transitions-hil.pt'
        temporary = out_path.with_suffix('.partial')
        torch.save(relabeled, temporary)
        temporary.replace(out_path)
        hil_stats = dict(
            hil_windows=len(cases),
            hil_accepted=accepted_count,
            hil_rejected=rejected_count,
            hil_source_fit_failed=src_fail,
            hil_target_fit_failed=tgt_fail,
            hil_inversion_seconds=float(time.monotonic() - started),
        )
        (ep_dir / 'hil-inversion').mkdir(parents=True, exist_ok=True)
        (ep_dir / 'hil-inversion' / 'summary.json').write_text(json.dumps(hil_stats, indent=2) + '\n')
        return hil_stats, out_path

    def _learn(self, ep, labels):
        try:
            label_result = labels.result()
            if self.training_error:
                raise RuntimeError('A preceding accepted trajectory failed; later updates are stopped')
            transitions_file = (label_result.get('transitions_file')
                                if isinstance(label_result, dict) else None)
            self.backend.commands.put(dict(directory=str(self._directory(ep)), episode_id=ep.episode_id,
                recording_index=ep.recording_index, environment_steps=self.environment_steps,
                transitions_file=transitions_file,
                wandb_run_id=self.settings['wandb_run'].id if self.settings.get('wandb_run') else None))
            while True:
                event = self.backend.receive()
                if event['kind'] == 'metrics':
                    if self.settings.get('wandb_run'):
                        self.settings['wandb_run'].log({f'train/{key}': value
                            for key, value in event['values'].items() if key != 'episode_id'})
                    continue
                if event['kind'] == 'cost_diagnostics':
                    if self.settings.get('wandb_run'):
                        import wandb
                        self.settings['wandb_run'].log(dict(
                            **{'cost_diagnostics/'+k:wandb.Image(v) for k,v in event['images'].items()},
                            cost_diagnostic_critic_step=event['critic_step']))
                    continue
                if event['kind'] != 'complete' or event['episode_id'] != ep.episode_id:
                    raise RuntimeError(f'Unexpected learner completion: {event}')
                with self.lock:
                    ep.learned = True
                    self.completed = event['completed']
                    self.latest_checkpoint = event['checkpoint']
                    self.learner_status = {key: event[key] for key in ('replay_chunks', 'actor_updates')}
                    if self.settings['learner'].get('cost_event'):
                        self.learner_status['critic_updates'] = event['critic_updates']
                    self._record(ep)
                    self._summary()
                if self.settings.get('hil_inversion'):
                    for obs_cache in self._directory(ep).glob('chunk-obs-*.npz'):
                        obs_cache.unlink(missing_ok=True)
                break
        except Exception as error:
            traceback.print_exc()
            with self.lock:
                self.training_error = str(error)
                ep.error = str(error)
                self._record(ep)
                self._summary()

    def close(self):
        self.reward_worker.shutdown(wait=True)
        self.learning_worker.shutdown(wait=True)
        if self.backend is not None:
            self.backend.close()
        self.obs_writer.shutdown(wait=True)
        self.writer.shutdown(wait=True)

    def disconnect(self, episode_id):
        with self.lock:
            if self.active is not None and self.active.episode_id == episode_id:
                self.active.closed, self.active.reason = True, 'unknown'
                self.active.error = 'Control client disconnected before a clean trajectory end'
                self._record(self.active)
                self.active = None

    def resume(self, checkpoint):
        import torch
        self.start(checkpoint)
        counters = torch.load(checkpoint, map_location='cpu', weights_only=False)
        metadata = counters['metadata']
        if metadata['config_sha256'] != self.config_sha256:
            raise ValueError('Online DSRL configuration changed; cannot continue the same run')
        learned = set(metadata['learned_episode_ids'])
        self.completed = counters['episodes']
        rollout_path = self.output / 'rollout-state.pt'
        rollout = (torch.load(rollout_path, map_location='cpu', weights_only=False)
                   if rollout_path.exists() else counters.get('rollout_state', counters))
        if 'config_sha256' in rollout and rollout['config_sha256'] != self.config_sha256:
            raise ValueError('Rollout resume configuration changed')
        self.agent.prior_rng.set_state(rollout['prior_rng'].cpu())
        torch.set_rng_state(rollout['torch_rng'].cpu())
        if self.agent.device.type == 'cuda':
            torch.cuda.set_rng_state(rollout['cuda_rng'].cpu(), self.agent.device)
        for path in sorted((self.output / 'replay').glob('*/episode.json')):
            row = json.loads(path.read_text())
            ep = Episode(row['episode_id'], row['recording_episode_index'], row['task'])
            ep.directory = path.parent
            ep.policy_version = row['policy_version']
            ep.action_control = row.get('action_control')
            ep.actor_updates, ep.warmup = row.get('actor_updates', 0), row.get('warmup', True)
            ep.segment_start, ep.source_breaks = row.get('segment_start', 0), row.get('source_breaks', [])
            ep.published, ep.closed, ep.reason = row['published_steps'], row['closed'], row['end_reason']
            ep.score, ep.error, ep.learned = row['score'], row['error'], ep.episode_id in learned
            self.episodes[ep.recording_index] = ep
            if not ep.closed:
                ep.closed, ep.reason = True, 'unknown'
                ep.error = 'Interrupted before the final post-action observation'
            if not ep.learned and ep.closed and not ep.error:
                transitions = path.parent / 'transitions.pt'
                if transitions.exists():
                    ep.transitions = torch.load(transitions, map_location='cpu', weights_only=False)
                    if ep.transitions:
                        with np.load(path.parent / 'initial.npz', allow_pickle=False) as data:
                            ep.frames = [data['frame'].copy()]
                        for index in range(ep.transitions[-1].frame_indices[-1]):
                            step_path = path.parent / f'step-{index:06d}.npz'
                            segment_path = path.parent / f'segment-{index+1:06d}-initial.npz'
                            if step_path.exists():
                                with np.load(step_path, allow_pickle=False) as data:
                                    ep.frames.append(data['post_frame'].copy())
                            else:
                                with np.load(segment_path, allow_pickle=False) as data:
                                    ep.frames.append(data['frame'].copy())
            self._record(ep)
        discarded_steps = sum(json.loads(path.read_text())['published_steps']
                              for path in (self.output / 'discarded').glob('*.json'))
        self.environment_steps = (metadata.get('rollout_environment_steps_offset', 0)
                                  + sum(ep.published for ep in self.episodes.values()) + discarded_steps)
        self._save_rollout_state()
        self._summary()
        return metadata['wandb_run_id']

    def resume_pending(self):
        for ep in self.episodes.values():
            if ep.closed and ep.score is not None and not ep.learned and not ep.error:
                self._schedule(ep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    from process.runtime_checks import load_settings
    cfg = load_settings(args.config)
    if cfg['format'] != 'r1lite_dsrl_online_v1':
        raise ValueError('Expected an R1 Lite DSRL online configuration')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(cfg['physical_gpu'])
    from process.frozen_vla_client import FrozenVLAClient
    from process.reward_client import RewardClient
    from openpi_client import msgpack_numpy
    from websockets.sync.server import serve
    import torch
    import wandb

    torch.manual_seed(cfg['seed'])
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.set_num_threads(cfg['torch_num_threads'])
    frozen = FrozenVLAClient(cfg['vla_host'], cfg['vla_port'])
    if not frozen.metadata['paired_prepared'] or frozen.metadata['rtc_delay'] != 5:
        raise ValueError('Frozen grippers require paired decoding against one prepared observation')
    if (frozen.metadata['model_horizon'], frozen.metadata['noise_dim']) != (
            cfg['learner']['model_horizon'], cfg['learner']['noise_dim']):
        raise ValueError('Learner and frozen VLA noise contracts disagree')
    if cfg['learner'].get('cost_event'):
        reward_context = nullcontext(None)
    else:
        reward_context = RewardClient(cfg['reward_address'], timeout=cfg['reward_timeout_s'],
                                       context_frames=cfg['reward_context_frames'])
    inverter = None
    if cfg.get('hil_inversion'):
        from process.serve_hil_inverter import HILInverterClient
        inverter = HILInverterClient(cfg['hil_inversion']['host'], cfg['hil_inversion']['port'])
        if Path(inverter.metadata['vla_checkpoint']).resolve() != Path(frozen.metadata['vla_checkpoint']).resolve():
            inverter.close()
            raise ValueError('HIL inverter VLA checkpoint differs from frozen VLA server')
    with reward_context as reward:
        learner = OnlineDSRL(cfg, frozen, reward, device='cuda:0', inverter=inverter)
        learner.agent.warm_actor()
        run_id = learner.resume(args.resume) if args.resume else None
        learner.start()
        run = wandb.init(project=cfg['wandb_project'], name=cfg['run_name'], group=cfg['run_group'],
                         config=cfg, dir=cfg['output'], mode=cfg['wandb_mode'],
                         id=run_id, resume='must' if run_id else None)
        run.define_metric('train/updates')
        run.define_metric('train/*', step_metric='train/updates')
        run.define_metric('episode/recording_episode_index')
        run.define_metric('episode/*', step_metric='episode/recording_episode_index')
        if cfg['learner'].get('cost_event'):
            run.define_metric('cost_diagnostic_critic_step')
            run.define_metric('cost_diagnostics/*', step_metric='cost_diagnostic_critic_step')
        cfg['wandb_run'] = run
        learner.resume_pending()
        metadata = dict(server_name='robometer-dsrl-online', action_mode='qpos',
                        chunk_size=cfg['learner']['chunk_size'], action_dim=14, supports_reset=False,
                        control_hz=cfg['control_hz'], rtc_delay=5, model_horizon=50,
                        max_source_gap_s=cfg['max_source_gap_s'],
                        actor_deadline_s=cfg['rtc_deadline_s'])
        metadata['cost_event_feedback'] = bool(cfg['learner'].get('cost_event'))
        def handler(connection):
            packer = msgpack_numpy.Packer()
            connection.send(packer.pack(metadata))
            owned_episode = None
            try:
                for message in connection:
                    try:
                        request = msgpack_numpy.unpackb(message)
                        result = learner.request(request)
                        if request['kind'] == 'begin':
                            owned_episode = result['episode_id']
                        elif request['kind'] in ('end', 'discard', 'abort'):
                            owned_episode = None
                    except Exception as error:
                        result = dict(ok=False, error=str(error), error_kind=(
                            'source_discontinuity' if isinstance(error, SourceDiscontinuity) else 'fatal'))
                    connection.send(packer.pack(result))
            finally:
                learner.disconnect(owned_episode)
        try:
            with serve(handler, '127.0.0.1', cfg['serving_port'], compression=None, max_size=None) as server:
                server.serve_forever()
        finally:
            learner.close()
            if inverter is not None:
                inverter.close()
            run.finish()


if __name__ == '__main__':
    main()
