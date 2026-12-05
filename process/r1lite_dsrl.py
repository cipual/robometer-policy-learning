"""R1 Lite DSRL learner, frozen-VLA noise contract, and asynchronous episode relabeling."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Callable

import gymnasium as gym
import numpy as np
import torch
from tqdm import tqdm

from robometer_policy_learning.algorithms.sac.configuration_sac import SACConfig
from robometer_policy_learning.buffers.replay_buffer import ReplayBuffer
from robometer_policy_learning.modules.transformer import (
    TransformerActor, TransformerActorConfig, TransformerCritic, TransformerCriticConfig,
)


@dataclass
class NoiseTransition:
    observation: dict
    noise: np.ndarray
    next_observation: dict
    frame_indices: list[int]
    done: bool
    truncated: bool
    success: bool
    cost_info: dict | None = None
    reference_noise: np.ndarray | None = None


def compose_qpos_actions(result, chunk_size, *, frozen_grippers):
    """Keep the arm proposal and replace only the two R1 Lite gripper commands."""
    branches = {}
    for key in ('actions', 'baseline_actions') if frozen_grippers else ('actions',):
        value = np.asarray(result[key], dtype=np.float32)[:chunk_size]
        if value.shape != (chunk_size, 14) or not np.isfinite(value).all():
            raise ValueError('Frozen VLA must return finite chunks of R1 Lite qpos commands')
        branches['dsrl_actions' if key == 'actions' else key] = value.copy()
    actions = branches['dsrl_actions'].copy()
    if frozen_grippers:
        actions[:, [6, 13]] = branches['baseline_actions'][:, [6, 13]]
    return actions, branches


def noise_model_spaces(config):
    if config.get('cost_event') and 'phase' in config['features']:
        raise ValueError('Global Cost-event actor and C cannot receive semantic phase features')
    from process.noise_selection import load_noise_selection, uses_noise_delta
    selection = load_noise_selection(config['noise_selection_config']) if config.get('noise_selection_config') else None
    features = gym.spaces.Dict({key: gym.spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
                               for key, size in config['features'].items()})
    bound = config['noise_bound']
    noise = gym.spaces.Box(-bound, bound, shape=(config['noise_dim'],), dtype=np.float32)
    return noise, dict(observation_space=features, action_space=noise, chunk_size=config['model_horizon'],
                      use_language_embeddings=False, dinov2_model=None, dinov2_processor=None,
                      sequence_condition_dim=config['noise_dim'] if uses_noise_delta(selection) else 0,
                      featurizer={key: [384] for key in config['features']})


def score_transitions(reward_client, config, frames, transitions, task, episode_id):
    executed = [index for transition in transitions for index in transition.frame_indices]
    if (not executed or executed != sorted(set(executed)) or executed[0] < 1
            or executed[-1] >= len(frames) or any(frame is None for frame in frames)):
        raise ValueError('Valid transitions require ordered real post-action frames')
    for transition in transitions:
        if transition.frame_indices != list(range(transition.frame_indices[0], transition.frame_indices[-1]+1)):
            raise ValueError('A transition cannot cross a censored source window')
    indices = [transition.frame_indices[-1] for transition in transitions]
    parts = []
    batch_size = config['reward_batch_size']
    for start in tqdm(range(0, len(indices), batch_size), desc=f'Robometer {episode_id[:8]}', mininterval=10):
        batch = indices[start:start + batch_size]
        parts.append(np.asarray(reward_client.predict(frames[:batch[-1] + 1], batch, task, episode_id),
                                dtype=np.float32))
    return np.concatenate(parts, axis=1)


class R1LiteNoisePolicy:
    """Rollout-only actor; no replay, critic, optimizer or reward worker."""
    def __init__(self, frozen_infer: Callable, config, device):
        self.frozen_infer = frozen_infer
        self.config = config
        from process.noise_selection import load_noise_selection
        self.noise_selection = (load_noise_selection(config['noise_selection_config'])
                                if config.get('noise_selection_config') else None)
        self.device = torch.device(device)
        self.prior_rng = torch.Generator(device='cpu').manual_seed(config['warmup_seed'])
        _, common = noise_model_spaces(config)
        self.actor = TransformerActor(TransformerActorConfig(**common, **config['actor'])).to(self.device).eval()

    def warm_actor(self):
        """Warm the complete actor input contract without consuming rollout RNG."""
        from process.noise_selection import condition_observation
        devices = [self.device] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            observation = {key: torch.zeros((1, size), device=self.device)
                           for key, size in self.config['features'].items()}
            reference = torch.zeros((1, self.config['model_horizon'], self.config['noise_dim']),
                                    device=self.device)
            self.actor.act(condition_observation(observation, reference, self.noise_selection))
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def select_chunk(self, vla_observation, features, deterministic=False, *, warmup=False):
        obs = {}
        for key, size in self.config["features"].items():
            feature = np.asarray(features[key], dtype=np.float32)
            if feature.shape != (size,) or not np.isfinite(feature).all():
                raise ValueError(f"Invalid DSRL observation feature: {key}")
            obs[key] = torch.tensor(feature[None], device=self.device)
        prior = torch.randn((self.config['model_horizon'], self.config['noise_dim']),
                            generator=self.prior_rng).numpy()
        from process.noise_selection import condition_observation, uses_noise_delta
        if warmup:
            raw_noise = prior
        else:
            conditioned = condition_observation(obs, torch.as_tensor(prior[None], device=self.device),
                                                self.noise_selection)
            noise, _ = self.actor.act(conditioned, deterministic=deterministic)
            raw_noise = noise[0].cpu().numpy()
        proposed = raw_noise.copy()
        if self.noise_selection is not None:
            from process.noise_selection import edit_window, select_noise_numpy
            window = edit_window(self.noise_selection)
            if uses_noise_delta(self.noise_selection):
                delta = (np.zeros_like(prior) if warmup else
                         raw_noise / self.config['noise_bound'] * self.noise_selection['max_delta_abs'])
                if window is not None:
                    scoped = np.zeros_like(delta)
                    scoped[window[0]:window[1]] = delta[window[0]:window[1]]
                    delta = scoped
                proposed = prior + delta
                raw_noise = prior.copy() if warmup else select_noise_numpy(
                    raw_noise, prior, self.noise_selection, self.config['noise_bound'])
            else:
                raw_noise = select_noise_numpy(raw_noise, prior, self.noise_selection, self.config['noise_bound'])
        result = self.frozen_infer(vla_observation, noise=raw_noise, baseline_noise=prior)
        actions, proposals = compose_qpos_actions(result, self.config['chunk_size'], frozen_grippers=True)
        if self.noise_selection is not None:
            from process.noise_selection import edit_window
            delta = raw_noise - prior
            window = edit_window(self.noise_selection)
            active_delta = delta[window[0]:window[1]] if window is not None else delta
            proposals.update(actor_proposed_noise=proposed, selected_noise=raw_noise.copy(),
                             noise_delta_rms=np.asarray(np.sqrt(np.mean(active_delta.astype(np.float64) ** 2))),
                             noise_delta_max=np.asarray(np.abs(delta).max()))
            if uses_noise_delta(self.noise_selection):
                proposals['actor_proposed_delta'] = proposed - prior
        proposals['baseline_noise'] = prior.copy()
        from process.noise_selection import edit_window
        proposals['noise_source'] = np.asarray('base_gaussian_warmup' if warmup else
                                               'dsrl_reference_conditioned_window_noise_delta' if edit_window(self.noise_selection) is not None else
                                               'dsrl_reference_conditioned_noise_delta' if uses_noise_delta(self.noise_selection) else
                                               'dsrl_local_noise_actor' if self.noise_selection else 'dsrl_actor')
        return actions, raw_noise / self.config['noise_bound'], proposals


class R1LiteDSRL(R1LiteNoisePolicy):
    def __init__(self, frozen_infer: Callable, reward_client, config, device):
        super().__init__(frozen_infer, config, device)
        self.reward_client = reward_client
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="robometer")
        self.pending = []
        self.buffer = ReplayBuffer(capacity=config["capacity"])
        sampling = config.get('cost_event', {}).get('sampling', {})
        hil = sampling.get('kind') == 'online_hil_demo_1to1_v1'
        self.demo_buffer = ReplayBuffer(capacity=config['capacity']) if hil else None
        self.autonomous_success_buffer = (ReplayBuffer(capacity=config['capacity'])
            if sampling and not hil else None)
        noise, common = noise_model_spaces(config)
        critic = TransformerCritic(TransformerCriticConfig(**common, **config["critic"], use_action=True)).to(self.device)
        algorithm_config = SACConfig(actor=self.actor, critic=critic, action_space=noise,
                                     buffer=self.buffer, **config['sac'])
        if config.get('cost_event'):
            from process.cost_event_learner import CostEventSAC
            self.algorithm = CostEventSAC(algorithm_config, config['cost_event'], self.autonomous_success_buffer,
                                          demo_buffer=self.demo_buffer,
                                          noise_selection=self.noise_selection,
                                          noise_bound=config['noise_bound'])
        else:
            self.algorithm = algorithm_config.create()
        self.actor.train()

    @property
    def actor_updates(self):
        return getattr(self.algorithm, 'actor_updates', self.algorithm._n_updates)

    @property
    def admitted_h8_count(self):
        if not self.config.get('cost_event'):
            return self.buffer.size()
        return sum(bool(t.info and t.info['cost_full_h8'] and
                        (np.isfinite(t.info['cost_mc']) or t.info['cost_td_valid']))
                   for t in self.buffer.get_all_transitions())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.executor.shutdown(wait=True)

    def succeeded(self, frames, task, episode_id):
        if self.config["success_threshold"] is None:
            raise ValueError("Automatic success termination is disabled; use the operator outcome")
        _, success = self.reward_client.predict(frames, [len(frames) - 1], task, episode_id)
        return bool(success[0] > self.config["success_threshold"])

    def submit_episode(self, frames, transitions, task, episode_id):
        if not transitions or not (transitions[-1].done or transitions[-1].truncated):
            raise ValueError("Submit an episode after termination or time limit")
        future = self.executor.submit(self._scores, frames, transitions, task, episode_id)
        self.pending.append((episode_id, transitions, future))
        return future

    def _scores(self, frames, transitions, task, episode_id):
        return score_transitions(self.reward_client, self.config, frames, transitions, task, episode_id)

    def collect_rewards(self, wait=False):
        count = 0
        while self.pending and (wait or self.pending[0][2].done()):
            episode_id, transitions, future = self.pending[0]
            progress, _ = future.result()
            for step, transition in enumerate(transitions):
                reward = float(progress[step] - self.config["step_penalty"]
                               + self.config["success_bonus"] * transition.success)
                self.buffer.add(transition.observation, transition.noise, reward, transition.next_observation,
                                transition.done, transition.truncated, episode_id=episode_id, step_in_episode=step)
                count += 1
            self.pending.pop(0)
        return count

    def train_after_episode(self, decision_steps):
        self.collect_rewards()
        if self.admitted_h8_count < self.algorithm.batch_size:
            return {}
        return self.algorithm.train_step(rollout_step=decision_steps) or {}

    def add_transition(self, transition, reward, *, episode_id, step_in_episode):
        buffers = [self.buffer]
        if self.config.get('cost_event') and transition.cost_info is None:
            raise ValueError('Cost-only replay requires actual cost-event supervision')
        if self.demo_buffer is not None:
            info = transition.cost_info
            if info['human_intervention']:
                behavior = info.get('rl_action_kind') == 'recorded_behavior_with_human_assistance'
                if not behavior and not info['noise_inversion']['accepted']:
                    raise ValueError('Human transitions require a verified action-to-noise label')
                buffers.append(self.demo_buffer)
        if self.autonomous_success_buffer is not None and transition.cost_info['cost_autonomous_success']:
            buffers.append(self.autonomous_success_buffer)
        for buffer in buffers:
            buffer.add(transition.observation, transition.noise, reward, transition.next_observation,
                       transition.done, transition.truncated, episode_id=episode_id,
                       step_in_episode=step_in_episode)
            if transition.cost_info is not None:
                buffer.update_info(episode_id, step_in_episode, transition.cost_info)

    def save_checkpoint(self, path, *, environment_steps, episodes, metadata=None, rollout_state=None):
        """Save learner, replay and RNG together at a completed-episode boundary."""
        self.collect_rewards(wait=True)
        components = {}
        for key in self.algorithm.component_names:
            value = getattr(self.algorithm, key, None)
            if value is None:
                continue
            components[key] = (value.detach().cpu() if isinstance(value, torch.Tensor)
                               else value.state_dict())
        state = {"format": "r1lite_dsrl_checkpoint_v1", "config": self.config,
                 "components": components, "replay": self.buffer.get_all_transitions(),
                 "updates": self.algorithm._n_updates,
                 "environment_steps": environment_steps, "episodes": episodes,
                 "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                 "torch_rng": torch.get_rng_state(),
                 "prior_rng": self.prior_rng.get_state(),
                 "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None}
        if self.config.get('cost_event'):
            state['cost_actor_updates'] = self.algorithm.actor_updates
            if self.algorithm.teacher_supervision is not None:
                state['cost_teacher_updates'] = self.algorithm.teacher_updates
        if self.autonomous_success_buffer is not None:
            state['autonomous_success_replay'] = self.autonomous_success_buffer.get_all_transitions()
        if self.demo_buffer is not None:
            state['demo_replay'] = self.demo_buffer.get_all_transitions()
        if metadata is not None:
            state["metadata"] = metadata
        if rollout_state is not None:
            state['rollout_state'] = rollout_state
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        torch.save(state, temporary)
        temporary.replace(path)

    def load_checkpoint(self, path):
        """Restore an owned local checkpoint into the existing parameter objects.

        Replay contains NumPy arrays and Transition records, so this loader is
        for this project's trusted local outputs, not arbitrary downloaded files.
        """
        if self.pending:
            raise ValueError("Cannot resume while reward jobs are pending")
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state["format"] != "r1lite_dsrl_checkpoint_v1" or state["config"] != self.config:
            raise ValueError("DSRL checkpoint runtime configuration changed")
        if (self.config.get('cost_event', {}).get('algorithm') == 'sac' and
                not {'log_ent_coef', 'ent_coef_optimizer'} <= state['components'].keys()):
            raise ValueError('SAC checkpoint must preserve temperature and its optimizer state')
        for key, value in state["components"].items():
            component = getattr(self.algorithm, key)
            if isinstance(component, torch.Tensor):
                with torch.no_grad():
                    component.copy_(value)
            else:
                component.load_state_dict(value)
        buffers = [(self.buffer, state['replay'])]
        if self.autonomous_success_buffer is not None:
            buffers.append((self.autonomous_success_buffer, state['autonomous_success_replay']))
        if self.demo_buffer is not None:
            buffers.append((self.demo_buffer, state['demo_replay']))
        for buffer, transitions in buffers:
            buffer.clear()
            for transition in transitions:
                buffer.add(transition.obs, transition.action, transition.reward, transition.next_obs,
                           transition.done, transition.truncated, episode_id=transition.episode_id,
                           step_in_episode=transition.step_in_episode, timestamp=transition.timestamp)
                if transition.info is not None:
                    buffer.update_info(transition.episode_id, transition.step_in_episode, transition.info)
        self.algorithm._n_updates = state["updates"]
        if self.config.get('cost_event'):
            self.algorithm.actor_updates = state['cost_actor_updates']
            if self.algorithm.teacher_supervision is not None:
                self.algorithm.teacher_updates = state['cost_teacher_updates']
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        self.prior_rng.set_state(state['prior_rng'].cpu())
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), self.device)
        result = {key: state[key] for key in ("environment_steps", "episodes", "updates")}
        if "metadata" in state:
            result["metadata"] = state["metadata"]
        return result
